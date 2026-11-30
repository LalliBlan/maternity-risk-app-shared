"""Deterministic nutrition review policy; never represents clinical assessment."""
from time import perf_counter
from maternal_risk_ai.schemas.agent_output import ExecutionMetadata
from maternal_risk_ai.schemas.clinical_review import ClinicalReviewResult, SourceReviewReceipt
from maternal_risk_ai.guardrails.orchestration_validation import validate_specialist
from maternal_risk_ai.tools.clinical_review_tools import payload_digest


def expected_source_receipt(candidate, evidence, state):
    settings = state.settings
    if (settings.nutrition_review_policy != 'source_only_demo'
            or not settings.presentation_mode_enabled or settings.nutrition_source_policy != 'demo'
            or settings.app_env not in ('local','development','test')
            or state.request.is_synthetic is not True or state.source is None
            or evidence.component != 'nutrition' or candidate.is_synthetic is not True):
        raise ValueError('source_review_context_rejected')
    # Recompute routing from the current versioned KB; do not trust the LLM's
    # document ID or its copy of the route. This also checks every citation,
    # passage, restriction, warning, prediction and applicability condition.
    checked = validate_specialist('nutrition',candidate,state)
    if (checked.status != 'education' or checked.route.source_policy != 'demo'
            or not checked.route.exercise_policy_version or not all(evidence.checks.model_dump().values())
            or evidence.payload_sha256 != payload_digest(candidate)):
        raise ValueError('source_review_grounding_failed')
    route = checked.route
    return SourceReviewReceipt(review_id=evidence.review_id, payload_sha256=evidence.payload_sha256,
        selected_diagnosis=route.selected_diagnosis, document_id=route.document_id,
        source_version=route.source_version, knowledge_base_version=route.knowledge_base_version,
        exercise_policy_version=route.exercise_policy_version)


def review_nutrition_source(candidate, evidence, state):
    start = perf_counter()
    try:
        receipt = expected_source_receipt(candidate,evidence,state)
        code = None
    except Exception:
        receipt, code = None, 'source_review_validation_failed'
    return ClinicalReviewResult(review=None, source_review=receipt, review_policy='source_only_demo',
        failure_code=code, execution=ExecutionMetadata(model_calls=0, tool_calls=0,
            input_tokens=0, output_tokens=0, latency_ms=(perf_counter()-start)*1000,
            application_validation_checked=True, failure_codes=(code,) if code else ()))


def validate_source_review(result, candidate, evidence, state):
    try:
        return (result is not None and result.review_policy == 'source_only_demo'
            and result.review is None and result.failure_code is None
            and not result.execution.failure_codes and result.execution.application_validation_checked
            and result.execution.model_calls == 0 and result.execution.tool_calls == 0
            and result.source_review == expected_source_receipt(candidate,evidence,state))
    except Exception:
        return False
