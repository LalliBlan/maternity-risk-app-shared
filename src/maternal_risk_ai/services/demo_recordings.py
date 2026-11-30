"""Save/replay through current deterministic validators; never imports an API runner."""
from datetime import datetime, timezone

from maternal_risk_ai.data_access.demo_store import DemoStore
from maternal_risk_ai.schemas.demo_recording import DemoRecording
from maternal_risk_ai.schemas.live_execution import LiveExecutionResult
from maternal_risk_ai.schemas.nutrition import NutritionRoutingPolicy
from maternal_risk_ai.schemas.orchestration import requested_components
from maternal_risk_ai.services.orchestration_state import WorkflowState
from maternal_risk_ai.guardrails.orchestration_validation import validate_specialist
from maternal_risk_ai.services.release_policy import decide_release
from maternal_risk_ai.tools.clinical_review_tools import build_review_evidence


def require_local(settings):
    if not settings.presentation_mode_enabled or settings.app_env not in ('local','development','test'):
        raise ValueError('Recording and replay require explicit local presentation mode')


def selection_identity(selection):
    return selection.model_dump(exclude={'execution_mode'})


def validate_released_result(resources, selection, settings, result):
    from maternal_risk_ai.services.provider_dashboard import selected_context, make_request, effective_settings
    require_local(settings)
    if not isinstance(result,LiveExecutionResult) or result.response.status!='completed':
        raise ValueError('Only completed live results can be recorded or replayed')
    result = LiveExecutionResult.model_validate(result.model_dump())
    response = result.response
    if (response.visit_id,response.prediction_run_id,response.selected_outcome,response.request_type) != (
            selection.visit_id,selection.prediction_run_id,selection.selected_outcome,selection.workflow):
        raise ValueError('Recording does not match the selected visit, outcome, or workflow')
    if result.workflow_id!=response.execution.workflow_id or result.case_reference.workflow_id!=result.workflow_id:
        raise ValueError('Live workflow identity mismatch')
    if (result.case_reference.visit_id,result.case_reference.prediction_run_id,result.case_reference.selected_outcome) != (
            selection.visit_id,selection.prediction_run_id,selection.selected_outcome):
        raise ValueError('Live case identity mismatch')
    if response.execution.failure_codes or result.cost.failure_codes or result.cost.unknown_usage_reserved_usd:
        raise ValueError('Failed or unknown-usage workflows cannot be recorded')
    source = selected_context(resources,selection)
    prediction = next(p for p in source.predictions if p.outcome_name==selection.selected_outcome)
    def restored(candidate):
        # JSON scalar unions can deserialize Decimal feature values as strings.
        # Require exact wire equality BEFORE restoring the original source types.
        if candidate is None or candidate.model_dump(mode='json') != prediction.model_dump(mode='json'):
            raise ValueError('Recorded authoritative prediction differs from current source')
        return prediction
    restored(response.authoritative_prediction)
    config = effective_settings(settings,selection)
    request = make_request(selection)
    state = WorkflowState(request,config,resources.dictionary,resources.knowledge.with_source_policy(config),
        NutritionRoutingPolicy(),{},source=source,workflow_id=result.workflow_id)
    expected = requested_components(request)
    reviews = {(r.review or r.source_review).reviewed_component:r for r in response.clinical_reviews if r.review or r.source_review}
    decisions = {d.component:d for d in response.release_decisions}
    if set(reviews)!=set(expected) or len(reviews)!=len(response.clinical_reviews) or set(decisions)!=set(expected) or len(decisions)!=len(response.release_decisions):
        raise ValueError('Missing or duplicate review/release records')
    api = [e for e in result.events if e.phase=='api' and e.status=='completed' and e.model_calls==1]
    required_review = {'clinical_review'} if 'risk' in expected or config.nutrition_review_policy=='full_clinical_review' else set()
    required_agents = set(expected)|required_review|({'orchestrator'} if result.mode=='orchestrator' else set())
    if not required_agents <= {e.agent for e in api}:
        raise ValueError('Missing successful live model execution records')
    replacements = {}
    for component in expected:
        field = 'risk_explanation' if component=='risk' else 'nutrition'
        candidate = getattr(response,field)
        if candidate is None or candidate.status not in ('explained','education'):
            raise ValueError('Recording requires released substantive content for every requested component')
        candidate = candidate.model_copy(update={'authoritative_prediction':restored(candidate.authoritative_prediction)})
        candidate = validate_specialist(component,candidate,state)
        review = reviews[component]
        evidence = build_review_evidence(component,candidate,state)
        if review.source_review is not None:
            evidence = evidence.model_copy(update={'review_id':review.source_review.review_id})
        else:
            review_models = {e.model_version for e in api if e.agent=='clinical_review'}
            if review.review is None or review.review.model_version not in review_models:
                raise ValueError('Review model metadata mismatch')
            evidence = evidence.model_copy(update={
                'review_id':review.review.review_id,'model_version':review.review.model_version})
        decision = decide_release(component,candidate,review,evidence,state)
        if not decision.released or decision!=decisions[component]:
            raise ValueError('Recorded content is not permitted by current release checks')
        replacements[field] = candidate
    for component in {'risk','nutrition'}-set(expected):
        if getattr(response,'risk_explanation' if component=='risk' else 'nutrition') is not None:
            raise ValueError('Unexpected recorded component')
    return result.model_copy(update={'response':response.model_copy(update={
        **replacements,'authoritative_prediction':prediction})})


def save_recording(resources, selection, settings, result, *, store=None):
    from maternal_risk_ai.services.provider_dashboard import source_fingerprint
    require_local(settings)
    if selection.execution_mode!='live':
        raise ValueError('Offline or replayed results cannot be saved as new live recordings')
    result = validate_released_result(resources,selection,settings,result)
    output = result.response.nutrition.output if result.response.nutrition else None
    record = DemoRecording(run_id=result.workflow_id,recorded_at=datetime.now(timezone.utc),selection=selection,
        source_fingerprint=source_fingerprint(),prediction_model_version=result.response.authoritative_prediction.model_version,
        source_policy_version=output.exercise_policy_version if output else None,result=result)
    (store or DemoStore()).save(record)
    return record


def replay_recording(resources, selection, settings, run_id, *, store=None):
    from maternal_risk_ai.services.provider_dashboard import source_fingerprint
    require_local(settings)
    record = (store or DemoStore()).get(run_id)
    if selection_identity(record.selection)!=selection_identity(selection):
        raise ValueError('Recording selection or nutrition policy does not match')
    if record.selection.execution_mode!='live' or record.source_fingerprint!=source_fingerprint():
        raise ValueError('Recording provenance is invalid or source evidence has changed')
    result = validate_released_result(resources,selection,settings,record.result)
    if record.prediction_model_version!=result.response.authoritative_prediction.model_version:
        raise ValueError('Recorded prediction version mismatch')
    output = result.response.nutrition.output if result.response.nutrition else None
    if record.source_policy_version!=(output.exercise_policy_version if output else None):
        raise ValueError('Recorded exercise policy version mismatch')
    return record.model_copy(update={'result':result})
