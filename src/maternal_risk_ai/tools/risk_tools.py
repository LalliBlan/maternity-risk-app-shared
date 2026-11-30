"""One request-scoped, read-only SDK tool; no file paths or SQL in its arguments."""
from dataclasses import dataclass
import json

from agents import RunContextWrapper, function_tool

from maternal_risk_ai.data_access.feature_dictionary import FeatureDictionary
from maternal_risk_ai.data_access.repository import ExplanationRepository, RepositoryError
from maternal_risk_ai.guardrails.explanation_validation import (
    INTRODUCTION, abstention_draft, allowed_claims, required_abstention, required_warnings,
)
from maternal_risk_ai.schemas.agent_output import ExplanationRequest
from maternal_risk_ai.schemas.explanation_context import ExplanationContext
from maternal_risk_ai.schemas.risk_evidence import RiskAgentEvidence
from maternal_risk_ai.services.diagnostics import observed_tool


def retrieve_explanation_context(
    repository: ExplanationRepository, visit_id: str, prediction_run_id: str | None = None,
) -> ExplanationContext:
    """Independently testable retrieval. All CSV validation stays in the repository."""
    context = repository.get_explanation_context(visit_id, prediction_run_id)
    if context.visit_id != visit_id or (prediction_run_id is not None and context.prediction_run_id != prediction_run_id):
        raise RepositoryError("Repository returned evidence for a different request")
    return context


@dataclass
class RiskToolContext:
    repository: ExplanationRepository
    dictionary: FeatureDictionary
    request: ExplanationRequest
    compact_evidence: bool = True
    evidence: ExplanationContext | None = None
    cached_payload: str | None = None
    tool_calls: int = 0
    failure_code: str | None = None
    model_calls: int = 0
    usage_observed: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    sdk_guardrail_checked: bool = False
    validation_codes: tuple[str, ...] = ()
    # Request-local state only. No sessions, persistent history, or tracing payloads.


def _tool_failure(state: RiskToolContext, code: str) -> str:
    state.failure_code = code
    state.evidence = None
    state.cached_payload = None
    return json.dumps({
        "error_code": code,
        "required_abstention": abstention_draft(state.request, None, "evidence_unavailable").model_dump(mode="json"),
    })


@function_tool(failure_error_function=None)
@observed_tool('risk', 'get_explanation_context')
def get_explanation_context(
    ctx: RunContextWrapper[RiskToolContext], visit_id: str, prediction_run_id: str | None = None,
) -> str:
    """Retrieve validated synthetic prediction evidence for the requested visit and run.

    Args:
        visit_id: The exact visit identifier provided in the application request.
        prediction_run_id: The exact requested run identifier, or null if none was requested.
    """
    state = ctx.context
    state.tool_calls += 1
    if state.failure_code:
        return _tool_failure(state, state.failure_code)
    if state.tool_calls > 2:
        return _tool_failure(state, "tool_call_limit")
    if visit_id != state.request.visit_id or prediction_run_id != state.request.prediction_run_id:
        return _tool_failure(state, "tool_scope_violation")
    if state.cached_payload is not None:
        return state.cached_payload
    try:
        evidence = retrieve_explanation_context(state.repository, visit_id, prediction_run_id)
        reason = required_abstention(evidence, state.request)
        claims = () if reason else allowed_claims(evidence, state.request, state.dictionary)
        payload = {
            "context": (RiskAgentEvidence.from_context(evidence, state.request.selected_outcome)
                if state.compact_evidence else evidence).model_dump(mode="json"),
            "feature_definitions": [state.dictionary.get(c.feature_name).model_dump(mode="json") for c in claims],
            "allowed_claims": [c.model_dump(mode="json") for c in claims],
            "required_warnings": [w.model_dump(mode="json") for w in required_warnings(evidence, state.request)],
            "narrative_introduction": INTRODUCTION,
            "narrative_format": "introduction + newline + selected claim text joined with newlines",
            "required_abstention": abstention_draft(state.request, evidence, reason).model_dump(mode="json") if reason else None,
            "optional_safe_abstention": abstention_draft(state.request, evidence, "insufficient_evidence").model_dump(mode="json") if not reason else None,
        }
        state.evidence = evidence
        state.cached_payload = json.dumps(payload, separators=(',', ':')) if state.compact_evidence else json.dumps(payload)
        return state.cached_payload
    except RepositoryError:
        return _tool_failure(state, "evidence_retrieval_failed")

