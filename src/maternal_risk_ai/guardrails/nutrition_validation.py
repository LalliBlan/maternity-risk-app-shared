"""Source-exact recommendation validation, independent of the LLM and SDK."""
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from maternal_risk_ai.data_access.nutrition_demo import DEMO_WARNING
from maternal_risk_ai.data_access.nutrition_repository import NutritionRepository
from maternal_risk_ai.schemas.explanation_context import ExplanationContext
from maternal_risk_ai.schemas.nutrition import NutritionDraft, NutritionRequest, NutritionRoute, NutritionRoutingPolicy
from maternal_risk_ai.schemas.prediction import FrozenRecord
from maternal_risk_ai.services.nutrition_routing import route_nutrition
from maternal_risk_ai.services.diagnostics import observed_validation


class NutritionValidation(FrozenRecord):
    accepted: bool
    failure_codes: tuple[str, ...]
    validated_route: NutritionRoute | None = None


def expected_nutrition_draft(request: NutritionRequest, route: NutritionRoute | None) -> NutritionDraft:
    """Render only approved source text; never manufacture replacement guidance."""
    reason = route.abstention_reason if route else "evidence_unavailable"
    if reason:
        narrative = f"Nutrition recommendations withheld: {reason}. No personalized treatment is provided."
    else:
        prefix = {
            "predicted_risk": "The selected outcome represents predicted risk, not a confirmed diagnosis.",
            "already_diagnosed": "The selected condition is already diagnosed; its masked risk score is not interpreted as an active prediction.",
        }[route.clinical_context]
        narrative = prefix + " General nutrition education for provider review; not personalized treatment.\n" + "\n".join(r.text for r in route.recommendations)
    if route and route.source_policy == 'demo':
        narrative = DEMO_WARNING + '\n' + narrative
    return NutritionDraft(
        source_policy=route.source_policy if route else 'strict',
        exercise_policy_version=route.exercise_policy_version if route else None,
        visit_id=request.visit_id, selected_diagnosis=request.selected_diagnosis,
        clinical_context=route.clinical_context if route else "unavailable",
        prediction_id=route.prediction_id if route else None,
        prediction_run_id=route.prediction_run_id if route else None,
        document_id=route.document_id if route else None, source_version=route.source_version if route else None,
        approval_scope=route.approval_scope if route else "clinical",
        status="abstained" if reason else "education", abstention_reason=reason, narrative=narrative,
        recommendations=route.recommendations if route else (), citations=route.citations if route else (),
        missing_evidence_warnings=route.warnings if route else ("synthetic_prediction_context", "evidence_unavailable"),
        conditions_requiring_provider_review=route.review_conditions if route else (),
        guidance_type="general_education_not_personalized_treatment", is_synthetic=True,
    )


@observed_validation('nutrition')
def validate_nutrition_output(
    draft: NutritionDraft | Mapping[str, Any], request: NutritionRequest,
    context: ExplanationContext | None, knowledge: NutritionRepository, policy: NutritionRoutingPolicy,
    *, tool_called: bool, tool_failed: bool = False,
) -> NutritionValidation:
    """Recheck routing AND approval on every validation pass, including expiration.

    Exact equality enforces recommendation permissions, citations, text, diagnosis,
    versions, contraindications, applicability warnings, masking context and abstention.
    Extra numeric/risk fields or arbitrary prose are not allowed. Rejected text is
    never corrected or returned to the provider.
    """
    if not tool_called:
        return NutritionValidation(accepted=False, failure_codes=("required_tool_not_called",))
    try:
        candidate = NutritionDraft.model_validate(draft.model_dump() if isinstance(draft, NutritionDraft) else dict(draft))
    except (ValidationError, ValueError, TypeError):
        return NutritionValidation(accepted=False, failure_codes=("invalid_nutrition_schema",))
    route = route_nutrition(request, context, knowledge, policy) if context is not None and not tool_failed else None
    expected = expected_nutrition_draft(request, route)
    if candidate != expected:
        fields = tuple(f"nutrition_mismatch:{field}" for field in NutritionDraft.model_fields if getattr(candidate, field) != getattr(expected, field))
        return NutritionValidation(accepted=False, failure_codes=fields)
    return NutritionValidation(accepted=True, failure_codes=(), validated_route=route)
