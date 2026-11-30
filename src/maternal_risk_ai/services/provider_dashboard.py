"""Framework-independent provider adapter. No model calls occur during browsing."""
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
from typing import MutableMapping

from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.config.agent_models import AGENT_NAMES, resolve_agent_model, resolve_agent_price
from maternal_risk_ai.data_access.csv_repository import CsvRepository
from maternal_risk_ai.data_access.feature_dictionary import FeatureDictionary
from maternal_risk_ai.data_access.nutrition_repository import NutritionRepository
from maternal_risk_ai.data_access.repository import RepositoryError
from maternal_risk_ai.live_agents import DATA, ROOT, LiveConfigurationError
from maternal_risk_ai.schemas.orchestration import OrchestratorRequest, requested_components
from maternal_risk_ai.schemas.provider import DashboardSelection


@dataclass(frozen=True)
class DashboardResources:
    repository: CsvRepository
    dictionary: FeatureDictionary
    knowledge: NutritionRepository


def source_fingerprint() -> str:
    """Invalidate resources/results on source changes, without reading credentials."""
    tables = ('pregnancies', 'prenatal_visits', 'feature_snapshot', 'predictions',
        'shap_top5', 'observations', 'snapshot_observation_sources')
    paths = [*(DATA/f'{name}.csv' for name in tables), DATA/'config_used.json', DATA/'manifest.json',
        DATA.parent/'dictionary_source.csv', * (ROOT/'data/knowledge').glob('*.json'),
        *(ROOT/'docs').glob('*Nutrition_Reference.docx')]
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def load_settings() -> Settings:
    return Settings(_env_file=ROOT/'.env')


def load_resources() -> DashboardResources:
    return DashboardResources(CsvRepository(DATA, provenance_policy='flag'),
        FeatureDictionary(DATA.parent/'dictionary_source.csv'),
        NutritionRepository(ROOT/'data/knowledge/nutrition.json', source_root=ROOT))


def selected_context(resources, selection: DashboardSelection):
    context = resources.repository.get_explanation_context(selection.visit_id, selection.prediction_run_id)
    if context.pregnancy_id != selection.pregnancy_id:
        raise RepositoryError('Selected visit does not belong to the selected pregnancy')
    return context


def longitudinal_contexts(resources, selection: DashboardSelection):
    """Latest timestamp per visit, lexical run-ID tie break; selected visit pinned.

    Visits without runs are retained as gaps. Invalid evidence fails closed rather
    than disappearing from the chart or being replaced by an older prediction.
    """
    selected_context(resources, selection)
    result = []
    for visit in resources.repository.list_visits(selection.pregnancy_id):
        run = selection.prediction_run_id if visit.visit_id == selection.visit_id else (
            max(visit.runs, key=lambda r: (r.prediction_timestamp, r.prediction_run_id)).prediction_run_id if visit.runs else None)
        context = resources.repository.get_explanation_context(visit.visit_id, run) if run else None
        result.append((visit, context))
    return tuple(result)


def effective_settings(base: Settings, selection: DashboardSelection) -> Settings:
    # Revalidate, so selecting demo cannot bypass the environment restriction.
    from maternal_risk_ai.services.presentation_budget import presentation_settings
    config = Settings.model_validate(base.model_dump() | {'nutrition_source_policy': selection.nutrition_policy, 'nutrition_review_policy': selection.review_policy})
    return presentation_settings(config,selection.workflow) if selection.execution_mode=='live' else config


def selection_key(selection, config, fingerprint):
    safe_settings = config.model_dump(mode='json', exclude={'openai_api_key'})
    safe_settings['api_key_present'] = bool(config.openai_api_key)
    payload = [selection.model_dump(mode='json'), safe_settings, fingerprint]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def invalidate_stale(state: MutableMapping, identity: str) -> None:
    if state.get('analysis_identity') != identity:
        for key in ('analysis_result', 'analysis_error', 'paid_confirmation', 'replay_metadata'):
            state.pop(key, None)
        state['analysis_identity'] = identity


def make_request(selection):
    return OrchestratorRequest(visit_id=selection.visit_id, prediction_run_id=selection.prediction_run_id,
        request_type=selection.workflow, selected_outcome=selection.selected_outcome, is_synthetic=True)


def live_preview(resources, selection, base):
    """No client is constructed. Price the first coordinator request, not the run."""
    from agents import AgentOutputSchema, ItemHelpers
    from maternal_risk_ai import live_agents
    from maternal_risk_ai.agents.orchestrator import create_orchestrator_agent
    from maternal_risk_ai.services.live_budget import prompt_token_reservation
    config = effective_settings(base, selection)
    selected_context(resources, selection)
    live_agents.validate_live_configuration(config, enabled=True)
    from maternal_risk_ai.services.presentation_budget import require_presentation_fit
    try:
        workflow_preview = require_presentation_fit(config,selection.workflow)
    except ValueError as error:
        raise LiveConfigurationError(str(error)) from None
    prepared = live_agents.prepare_case('orchestrator', selection.visit_id, selection.selected_outcome,
        selection.prediction_run_id, config, DATA, request_type=selection.workflow)
    request = prepared[0]
    agent = create_orchestrator_agent(request, config)
    input_text = json.dumps({'request_type': request.request_type, 'components': requested_components(request)})
    input_tokens = prompt_token_reservation(agent.instructions, ItemHelpers.input_to_new_input_list(input_text),
        agent.tools, AgentOutputSchema(agent.output_type), [], {})
    output_tokens = min(config.orchestrator_max_output_tokens, config.orchestrator_max_total_tokens)
    price = resolve_agent_price(config, 'orchestrator')
    reservation = price.estimate(input_tokens,output_tokens)
    if input_tokens > config.live_max_input_tokens_per_call or reservation > config.live_max_cost_usd:
        raise LiveConfigurationError('Initial coordinator reservation exceeds configured limits')
    return {'model': resolve_agent_model(config,'orchestrator').model, 'first_request_reservation_usd': str(reservation),
        'workflow_reservation': workflow_preview,
        'nutrition_review_policy': config.nutrition_review_policy,
        'agent_models': {name: resolve_agent_model(config,name).model_dump(mode='json') for name in AGENT_NAMES},
        'run_estimated_cost_cap_usd': str(config.live_max_cost_usd),
        'pricing_as_of': str(price.pricing_as_of),
        'input_usd_per_million': str(price.input_usd_per_million),
        'output_usd_per_million': str(price.output_usd_per_million),
        'max_model_calls': config.live_max_model_calls, 'max_tool_calls': config.orchestrator_max_total_tool_calls,
        'max_delegations': config.orchestrator_max_tool_calls, 'max_total_tokens': config.orchestrator_max_total_tokens,
        'max_reserved_input_tokens_per_call': config.live_max_input_tokens_per_call,
        'max_turns': {'orchestrator': config.orchestrator_max_turns, 'risk': config.risk_agent_max_turns,
            'nutrition': config.nutrition_agent_max_turns, 'clinical_review': config.clinical_review_max_turns},
        'max_output_tokens': {'orchestrator': config.orchestrator_max_output_tokens, 'risk': config.risk_agent_max_output_tokens,
            'nutrition': config.nutrition_agent_max_output_tokens, 'clinical_review': config.clinical_review_max_output_tokens},
        'timeouts_seconds': {'live_run': config.live_timeout_seconds, 'request': config.live_request_timeout_seconds,
            'orchestrator': config.orchestrator_timeout_seconds, 'specialist': config.orchestrator_specialist_timeout_seconds,
            'risk': config.risk_agent_timeout_seconds, 'nutrition': config.nutrition_agent_timeout_seconds,
            'clinical_review': config.clinical_review_timeout_seconds}}


async def execute_analysis(resources, selection, base, *, paid_confirmed=False):
    """Only call from an explicit form submission; no shell commands or UI logic."""
    from maternal_risk_ai import live_agents
    if selection.execution_mode=='replay':
        raise ValueError('Replay requires a validated recorded workflow ID; it never executes agents')
    config = effective_settings(base, selection)
    selected_context(resources, selection)
    if selection.execution_mode == 'live':
        if paid_confirmed is not True:
            raise LiveConfigurationError('Confirm this paid run before execution')
        live_preview(resources, selection, config)
        return await live_agents.run_live(enabled=True, mode='orchestrator', visit_id=selection.visit_id,
            selected_outcome=selection.selected_outcome, prediction_run_id=selection.prediction_run_id,
            settings=config, request_type=selection.workflow)
    from maternal_risk_ai.demo_models.clinical import ScriptedClinicalModel
    from maternal_risk_ai.demo_models.nutrition import ScriptedNutritionModel
    from maternal_risk_ai.demo_models.orchestrator import ScriptedOrchestratorModel
    from maternal_risk_ai.demo_models.risk import ScriptedRiskModel
    from maternal_risk_ai.services.orchestrator_service import orchestrate
    config = Settings.model_validate(config.model_dump() | {
        'openai_api_key': None, 'openai_model': 'offline-scripted-v1', 'live_api_enabled': False,
        'agent_model_overrides': {}})
    return await orchestrate(resources.repository, resources.dictionary, resources.knowledge,
        request=make_request(selection), settings=config,
        orchestrator_model=ScriptedOrchestratorModel(), risk_model=ScriptedRiskModel(),
        nutrition_model=ScriptedNutritionModel(), clinical_review_model=ScriptedClinicalModel())
