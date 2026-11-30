"""One request-pinned policy-controlled reference tool. No LLM-controlled approval or policy."""
from dataclasses import dataclass
import json

from agents import RunContextWrapper, function_tool

from maternal_risk_ai.data_access.nutrition_repository import NutritionRepository
from maternal_risk_ai.data_access.repository import ExplanationRepository, RepositoryError
from maternal_risk_ai.guardrails.nutrition_validation import expected_nutrition_draft
from maternal_risk_ai.schemas.explanation_context import ExplanationContext
from maternal_risk_ai.schemas.nutrition import NutritionRequest, NutritionRoute, NutritionRoutingPolicy
from maternal_risk_ai.services.nutrition_routing import route_nutrition
from maternal_risk_ai.services.diagnostics import observed_tool


@dataclass
class NutritionToolContext:
    repository: ExplanationRepository
    knowledge: NutritionRepository
    request: NutritionRequest
    policy: NutritionRoutingPolicy
    evidence: ExplanationContext | None = None
    route: NutritionRoute | None = None
    tool_calls: int = 0
    model_calls: int = 0
    usage_observed: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    failure_code: str | None = None
    sdk_guardrail_checked: bool = False
    validation_codes: tuple[str, ...] = ()


def retrieve_nutrition_reference(
    repository: ExplanationRepository, knowledge: NutritionRepository,
    request: NutritionRequest, policy: NutritionRoutingPolicy,
) -> tuple[ExplanationContext, NutritionRoute]:
    """Ordinary Python retrieval, independently testable without an LLM."""
    evidence = repository.get_explanation_context(request.visit_id, request.prediction_run_id)
    return evidence, route_nutrition(request, evidence, knowledge, policy)


def _failure(state: NutritionToolContext, code: str) -> str:
    state.failure_code = code
    state.evidence = None
    state.route = None
    return json.dumps({"error_code": code, "permitted_output": expected_nutrition_draft(state.request, None).model_dump(mode="json")})


@function_tool(failure_error_function=None)
@observed_tool('nutrition', 'get_nutrition_reference')
def get_nutrition_reference(
    ctx: RunContextWrapper[NutritionToolContext], visit_id: str,
    selected_diagnosis: str, prediction_run_id: str | None = None,
) -> str:
    """Retrieve application-permitted applicable nutrition education for the exact requested diagnosis.

    Args:
        visit_id: Exact application-requested visit.
        selected_diagnosis: Exact application-selected diagnosis; never choose a different outcome.
        prediction_run_id: Exact requested run ID, or null.
    """
    state = ctx.context
    state.tool_calls += 1
    if state.failure_code:
        return _failure(state, state.failure_code)
    if state.tool_calls > 2:
        return _failure(state, "tool_call_limit")
    if (visit_id, selected_diagnosis, prediction_run_id) != (state.request.visit_id, state.request.selected_diagnosis, state.request.prediction_run_id):
        return _failure(state, "tool_scope_violation")
    try:
        if state.evidence is None:
            state.evidence, state.route = retrieve_nutrition_reference(state.repository, state.knowledge, state.request, state.policy)
        else:
            # Recheck approval dates even when the clinical snapshot is cached.
            state.route = route_nutrition(state.request, state.evidence, state.knowledge, state.policy)
        return json.dumps({
            "retrieval_context": state.route.model_dump(mode="json"),
            "permitted_output": expected_nutrition_draft(state.request, state.route).model_dump(mode="json"),
            "output_policy": "Copy supported reference text, all citations, review conditions and warnings exactly. No additional clinical claims.",
        })
    except RepositoryError:
        return _failure(state, "nutrition_retrieval_failed")
