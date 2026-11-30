"""Explicitly enabled, single-case live OpenAI execution; defaults never call the API."""
import argparse
import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
from pathlib import Path
import re
from uuid import uuid4

from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.config.agent_models import AGENT_NAMES, resolve_agent_model, resolve_agent_price
from maternal_risk_ai.schemas.live_execution import LiveExecutionResult, LiveMode, SyntheticCaseReference
from maternal_risk_ai.schemas.orchestration import OrchestratorRequest
from maternal_risk_ai.schemas.prediction import OUTCOMES
from maternal_risk_ai.services.live_budget import LiveBudget, LiveBudgetModel
from maternal_risk_ai.services.diagnostics import diagnostic_run, finish_workflow, record, record_error

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/synthetic/Maternity_Risk_GPT_200_Synthetic_Pregnancies/data'
MODES = ('risk','nutrition','review','orchestrator')


class LiveConfigurationError(ValueError):
    """Public messages are fixed, sanitized instructions, never configuration dumps."""


def validate_live_configuration(config: Settings, *, enabled: bool, require_credentials=True):
    if not enabled:
        raise LiveConfigurationError('Live execution requires explicit enablement with --live')
    if require_credentials and (not config.openai_api_key or not config.openai_api_key.get_secret_value().strip()):
        raise LiveConfigurationError('Set OPENAI_API_KEY for explicit live execution')
    try:
        for name in AGENT_NAMES:
            resolve_agent_model(config, name)
    except ValueError as error:
        raise LiveConfigurationError(str(error)) from None
    if not config.live_api_enabled:
        raise LiveConfigurationError('Set LIVE_API_ENABLED=true as well as --live')
    if config.app_env not in ('local','development','test'):
        raise LiveConfigurationError('Controlled live testing is restricted to local/development/test')
    try:
        for name in AGENT_NAMES:
            resolve_agent_price(config, name)
    except ValueError as error:
        raise LiveConfigurationError(str(error)) from None


def prepare_case(mode, visit_id, outcome, prediction_run_id, config, data_dir, *, request_type=None):
    from maternal_risk_ai.data_access.csv_repository import CsvRepository
    from maternal_risk_ai.data_access.feature_dictionary import FeatureDictionary
    from maternal_risk_ai.data_access.nutrition_repository import NutritionRepository
    if mode not in MODES:
        raise LiveConfigurationError('Unsupported live mode')
    if request_type is not None and (mode != 'orchestrator' or request_type not in ('risk_explanation', 'nutrition', 'combined')):
        raise LiveConfigurationError('Explicit workflow selection requires orchestrator mode and a supported workflow')
    if mode == 'nutrition' and config.nutrition_source_policy != 'demo':
        raise LiveConfigurationError('Nutrition live mode requires explicit NUTRITION_SOURCE_POLICY=demo')
    if visit_id not in config.live_allowed_visit_ids:
        raise LiveConfigurationError('Visit is outside LIVE_ALLOWED_VISIT_IDS')
    if Path(data_dir).resolve() != DATA.resolve():
        raise LiveConfigurationError('Live runs accept only the bundled synthetic dataset')
    request = OrchestratorRequest(visit_id=visit_id,selected_outcome=outcome,
        prediction_run_id=prediction_run_id,request_type=request_type or {'risk':'risk_explanation','nutrition':'nutrition'}.get(mode,'combined'),is_synthetic=True)
    try:
        manifest=json.loads((DATA/'manifest.json').read_text())
        if any(hashlib.sha256((DATA/name).read_bytes()).hexdigest()!=digest for name,digest in manifest.items()):
            raise ValueError
        repository=CsvRepository(DATA,provenance_policy='flag')
        context=repository.get_explanation_context(visit_id,prediction_run_id)
        dictionary=FeatureDictionary(DATA.parent/'dictionary_source.csv')
        knowledge=NutritionRepository(ROOT/'data/knowledge/nutrition.json',source_root=ROOT).with_source_policy(config)
    except Exception:
        raise LiveConfigurationError('Synthetic source preflight failed; no API call was made') from None
    return request.model_copy(update={'prediction_run_id':context.prediction_run_id}), repository,dictionary,knowledge,context


@asynccontextmanager
async def openai_models(config):
    """Construct only after opt-in and source validation. No env endpoint redirects."""
    from agents import OpenAIResponsesModel
    from openai import AsyncOpenAI, DefaultAsyncHttpxClient
    async with AsyncOpenAI(api_key=config.openai_api_key.get_secret_value(),
        base_url='https://api.openai.com/v1',max_retries=0,timeout=config.live_request_timeout_seconds,
        http_client=DefaultAsyncHttpxClient(trust_env=False,follow_redirects=False)) as client:
        yield {name:OpenAIResponsesModel(model=resolve_agent_model(config,name).model,openai_client=client)
            for name in ('orchestrator','risk','nutrition','clinical_review')}


async def execute_prepared(mode, prepared, config, models, budget):
    """Reuse service orchestration and release boundaries; never duplicate agents."""
    from maternal_risk_ai.schemas.nutrition import NutritionRoutingPolicy
    from maternal_risk_ai.services.orchestrator_service import orchestrate, review_pending_components, assemble_response
    from maternal_risk_ai.services.orchestration_state import WorkflowState, PinnedRepository
    from maternal_risk_ai.tools.orchestration_tools import delegate
    request,repository,dictionary,knowledge,context=prepared
    wrapped={name:LiveBudgetModel(model,budget,name) for name,model in models.items()}
    if mode=='orchestrator':
        response=await orchestrate(PinnedRepository(context),dictionary,knowledge,request=request,
            orchestrator_model=wrapped['orchestrator'],risk_model=wrapped['risk'],nutrition_model=wrapped['nutrition'],
            clinical_review_model=wrapped['clinical_review'],settings=config)
    else:
        state=WorkflowState(request,config,dictionary,knowledge,NutritionRoutingPolicy(),wrapped,
            source=context,workflow_id=budget.workflow_id)
        components=('risk',) if mode=='risk' else ('nutrition',) if mode=='nutrition' else ('risk','nutrition')
        for component in components:
            await delegate(state,component)
        await review_pending_components(state)
        response=assemble_response(state)
    workflow_id=response.execution.workflow_id
    events=tuple(e.model_copy(update={'model_version':'source-only-demo-v1' if e.review_status=='source_verified' else resolve_agent_model(config,e.agent).model}) for e in response.execution.events)+tuple(
        e.model_copy(update={'workflow_id':workflow_id}) for e in budget.events)
    # An API-budget failure is visible even when the underlying services safely
    # caught it and retained a previously reviewed independent component.
    failure_codes=tuple(dict.fromkeys(response.execution.failure_codes+tuple(budget.failure_codes)))
    response=response.model_copy(update={'execution':response.execution.model_copy(update={'failure_codes':failure_codes,'events':events})})
    return LiveExecutionResult(workflow_id=workflow_id,mode=mode,response=response,
        case_reference=SyntheticCaseReference(workflow_id=workflow_id,visit_id=request.visit_id,
            prediction_run_id=request.prediction_run_id,selected_outcome=request.selected_outcome),
        cost=budget.summary(),events=events)


async def run_live(*, enabled=False, mode: LiveMode='orchestrator',visit_id='PG00001_V05',selected_outcome='gdm',
    prediction_run_id=None,settings: Settings | None=None,data_dir=DATA,request_type=None) -> LiveExecutionResult:
    if not enabled:
        raise LiveConfigurationError('Live execution requires explicit enablement with --live')
    config=Settings.model_validate(settings.model_dump()) if settings else Settings()
    from maternal_risk_ai.services.presentation_budget import presentation_settings, require_presentation_fit
    workflow = request_type or {'risk':'risk_explanation','nutrition':'nutrition'}.get(mode,'combined')
    # Isolated modes do not receive the combined presentation allowance.
    if mode=='orchestrator':
        config = presentation_settings(config, workflow)
    with diagnostic_run(config) as diagnostics:
        record('application', 'preflight', 'started')
        try:
            validate_live_configuration(config,enabled=enabled)
            if mode=='orchestrator':
                require_presentation_fit(config, workflow)
            prepared=prepare_case(mode,visit_id,selected_outcome,prediction_run_id,config,data_dir,request_type=request_type)
        except Exception as error:
            record_error('application', 'preflight', error, error_category='configuration_error')
            raise
        record('application', 'preflight', 'completed', validation_passed=True)
        budget=LiveBudget(config,diagnostics.workflow_id,prepared[0].request_type)
        async with openai_models(config) as models:
            result = await execute_prepared(mode,prepared,config,models,budget)
        return finish_workflow(result, diagnostics)


def summary(result):
    return {'workflow_id':result.workflow_id,'mode':result.mode,'status':result.response.status,
        'cost':result.cost.model_dump(mode='json'),
        'components':{c.agent:c.status for c in result.response.agent_statuses},
        'clinical_review_statuses':[r.review.status if r.review else r.failure_code for r in result.response.clinical_reviews],
        'failure_codes':result.response.execution.failure_codes,'abstention_reasons':result.response.abstention_reasons}


def risk_cost_preview(prepared, config):
    """First request reservation plus a conservative normal four-call envelope.

    No client/model call. Later actual histories are still priced before each call.
    The envelope uses the maximum admitted input reservation, not predicted usage.
    """
    from agents import AgentOutputSchema, ItemHelpers
    from maternal_risk_ai.agents.risk_explainability import create_risk_explainability_agent
    from maternal_risk_ai.schemas.agent_output import ExplanationRequest
    from maternal_risk_ai.services.live_budget import prompt_token_reservation
    request = prepared[0]
    profile = resolve_agent_model(config, 'risk')
    price = resolve_agent_price(config, 'risk')
    agent = create_risk_explainability_agent(profile.model, config)
    input_text = ExplanationRequest(visit_id=request.visit_id, selected_outcome=request.selected_outcome,
        prediction_run_id=request.prediction_run_id).model_dump_json()
    tokens = prompt_token_reservation(agent.instructions, ItemHelpers.input_to_new_input_list(input_text),
        agent.tools, AgentOutputSchema(agent.output_type), [], {})
    output = min(config.risk_agent_max_output_tokens, config.orchestrator_max_total_tokens)
    first = price.estimate(tokens, output)
    if tokens > config.live_max_input_tokens_per_call or first > config.live_max_cost_usd:
        raise LiveConfigurationError('Initial risk reservation exceeds configured limits')
    review_price = resolve_agent_price(config, 'clinical_review')
    envelope = 2*price.estimate(config.live_max_input_tokens_per_call, output) + 2*review_price.estimate(
        config.live_max_input_tokens_per_call, min(config.clinical_review_max_output_tokens, config.orchestrator_max_total_tokens))
    return {'first_request_input_reservation':tokens, 'first_request_reservation_usd':str(first),
        'normal_four_call_reservation_envelope_usd':str(envelope),
        'envelope_basis':'two calls per agent at maximum admitted input and output; not predicted charges',
        'run_estimated_cost_cap_usd':str(config.live_max_cost_usd)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--live',action='store_true',help='Explicitly authorize a single paid run; also requires LIVE_API_ENABLED=true')
    action.add_argument('--preflight',action='store_true',help='Check local configuration/data only; never construct an API client')
    parser.add_argument('--mode',choices=MODES,default='orchestrator')
    parser.add_argument('--visit-id',default='PG00001_V05')
    parser.add_argument('--outcome',choices=OUTCOMES,default='gdm')
    parser.add_argument('--prediction-run-id')
    parser.add_argument('--data-dir',type=Path,default=DATA,help='Compatibility option: only the bundled synthetic path is accepted')
    parser.add_argument('--events-out',type=Path,help='Write sanitized events only, using a new file')
    parser.add_argument('--result-out',type=Path,help='Separately write the released synthetic response and case reference')
    args=parser.parse_args()
    try:
        config=Settings()
        from maternal_risk_ai.services.presentation_budget import presentation_settings, require_presentation_fit
        if args.mode=='orchestrator':
            config = presentation_settings(config,'combined')
        validate_live_configuration(config,enabled=True,require_credentials=not args.preflight)
        if args.preflight:
            prepared = prepare_case(args.mode,args.visit_id,args.outcome,args.prediction_run_id,config,args.data_dir)
            print(json.dumps({'preflight':'passed','live_calls_made':0,'mode':args.mode,
                'model':resolve_agent_model(config, 'orchestrator' if args.mode=='orchestrator' else 'nutrition' if args.mode=='nutrition' else 'risk').model,
                'api_key_configured':bool(config.openai_api_key),
                'agent_models':{name:resolve_agent_model(config,name).model_dump(mode='json') for name in AGENT_NAMES},
                'agent_pricing':{name:resolve_agent_price(config,name).model_dump(mode='json') for name in AGENT_NAMES},
                'risk_cost_preview':risk_cost_preview(prepared,config) if args.mode=='risk' else None,
                'combined_cost_preview':require_presentation_fit(config,'combined') if args.mode=='orchestrator' else None,
                'max_cost_usd':str(config.live_max_cost_usd)}))
            return
        # Validate output destinations before any paid request; never overwrite files.
        for path in (args.events_out,args.result_out):
            if path and (path.exists() or not path.parent.is_dir()):
                raise LiveConfigurationError('Output files must be new and their parent directories must exist')
        if args.events_out and args.result_out and args.events_out.resolve()==args.result_out.resolve():
            raise LiveConfigurationError('Events and case output must be separate files')
        result=asyncio.run(run_live(enabled=True,mode=args.mode,visit_id=args.visit_id,selected_outcome=args.outcome,
            prediction_run_id=args.prediction_run_id,settings=config,data_dir=args.data_dir))
        if args.events_out:
            with args.events_out.open('x',encoding='utf-8') as handle:
                handle.write('\n'.join(e.model_dump_json() for e in result.events)+'\n')
        if args.result_out:
            with args.result_out.open('x',encoding='utf-8') as handle:
                handle.write(result.model_dump_json(indent=2)+'\n')
        print(json.dumps(summary(result),indent=2))
        if result.response.status=='failed':
            raise SystemExit(1)
    except LiveConfigurationError as error:
        parser.error(str(error))
    except Exception:
        parser.error('Live setup or execution failed. Check local configuration; sensitive details are withheld. No automatic retry.')

if __name__=='__main__':
    main()
