"""Deterministic narrative and evidence validation, independent of the SDK.

Free prose cannot be proven grounded using reference checks or keyword bans.
Milestone 2 therefore accepts only documented, source-derived claim sentences.
The model may select/order supplied drivers, but cannot add clinical conclusions.
"""
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from maternal_risk_ai.data_access.feature_dictionary import FeatureDictionary
from maternal_risk_ai.schemas.agent_output import (
    EvidenceReference, ExplanationRequest, ExplanationWarning, FeatureClaim, RiskExplanationDraft,
)
from maternal_risk_ai.schemas.explanation_context import ExplanationContext
from maternal_risk_ai.schemas.prediction import FrozenRecord, OutcomePrediction, Scalar
from maternal_risk_ai.services.diagnostics import observed_validation


INTRODUCTION = (
    "This synthetic explanation is not clinically validated. "
    "Supplied contributions describe model associations, not clinical causation."
)
ABSTENTIONS = {
    "masked_outcome": "The selected outcome is masked; no active model prediction or SHAP explanation is available.",
    "incomplete_provenance": "Observation provenance is incomplete; a trustworthy explanation cannot be provided.",
    "evidence_unavailable": "Validated evidence is unavailable; no risk explanation can be provided.",
    "insufficient_evidence": "The agent abstained because it could not produce a sufficiently grounded explanation.",
}


class ExplanationValidation(FrozenRecord):
    accepted: bool
    failure_codes: tuple[str, ...]


def selected_prediction(context: ExplanationContext, request: ExplanationRequest) -> OutcomePrediction:
    return next(p for p in context.predictions if p.outcome_name == request.selected_outcome)


def canonical_value(value: Scalar) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def required_warnings(context: ExplanationContext | None, request: ExplanationRequest) -> tuple[ExplanationWarning, ...]:
    warnings = [ExplanationWarning(code="synthetic_not_validated", feature_names=())]
    if context is None:
        return tuple(warnings + [ExplanationWarning(code="evidence_unavailable", feature_names=())])
    warnings.extend(ExplanationWarning(code=code, feature_names=()) for code in (
        "association_not_causation", "log_odds_not_percentage_points", "top_five_partial", "derived_lineage_not_verified",
    ))
    prediction = selected_prediction(context, request)
    groups = (
        ("missing_features", context.completeness.missing_snapshot_features),
        ("imputed_features", tuple(d.feature_name for d in prediction.top_5_shap if d.used_mock_imputation)),
        ("incomplete_provenance", context.completeness.missing_provenance_features),
    )
    for code, features in groups:
        if features:
            warnings.append(ExplanationWarning(code=code, feature_names=tuple(sorted(features))))
    if prediction.prediction_status != "scored":
        warnings.append(ExplanationWarning(code="masked_outcome", feature_names=()))
    return tuple(warnings)


def required_abstention(context: ExplanationContext | None, request: ExplanationRequest) -> str | None:
    if context is None:
        return "evidence_unavailable"
    if selected_prediction(context, request).prediction_status != "scored":
        return "masked_outcome"
    if context.completeness.status != "complete":
        return "incomplete_provenance"
    return None


def allowed_claims(context: ExplanationContext, request: ExplanationRequest, dictionary: FeatureDictionary) -> tuple[FeatureClaim, ...]:
    prediction = selected_prediction(context, request)
    claims = []
    for driver in prediction.top_5_shap:
        definition = dictionary.get(driver.feature_name)
        raw_value = canonical_value(driver.feature_value)
        value_text = (
            "has no observed value; mock imputation was used"
            if driver.used_mock_imputation else f"has recorded value {raw_value} {definition.unit}"
        )
        direction_text = {
            "increases": "increases the model score relative to its explanation baseline",
            "decreases": "decreases the model score relative to its explanation baseline",
            "neutral": "does not move the model score relative to its explanation baseline",
        }[driver.direction]
        text = (
            f"{driver.feature_name} ({definition.definition}) {value_text}. "
            f"Its supplied contribution of {driver.shap_value} log odds {direction_text}."
        )
        claims.append(FeatureClaim(
            feature_name=driver.feature_name, feature_value=raw_value,
            shap_value=str(driver.shap_value), direction=driver.direction,
            shap_scale=driver.shap_scale, used_mock_imputation=driver.used_mock_imputation,
            text=text,
            evidence=EvidenceReference(
                prediction_id=prediction.prediction_id, feature_snapshot_id=prediction.feature_snapshot_id,
                feature_name=driver.feature_name, rank=driver.rank,
            ),
        ))
    return tuple(claims)


def narrative_for(claims: tuple[FeatureClaim, ...]) -> str:
    return INTRODUCTION + "\n" + "\n".join(c.text for c in claims)


def abstention_draft(request: ExplanationRequest, context: ExplanationContext | None, reason: str) -> RiskExplanationDraft:
    prediction = selected_prediction(context, request) if context else None
    return RiskExplanationDraft(
        visit_id=request.visit_id, selected_outcome=request.selected_outcome,
        prediction_id=prediction.prediction_id if prediction else None,
        prediction_run_id=context.prediction_run_id if context else None,
        status="abstained", abstention_reason=reason,
        narrative=INTRODUCTION + "\n" + ABSTENTIONS[reason], contributing_features=(),
        warnings=required_warnings(context, request), is_synthetic=True, clinically_validated=False,
    )


@observed_validation('risk')
def validate_explanation(
    draft: RiskExplanationDraft | Mapping[str, Any], request: ExplanationRequest,
    context: ExplanationContext | None, dictionary: FeatureDictionary,
    *, evidence_was_retrieved: bool, tool_failed: bool = False,
) -> ExplanationValidation:
    """Fail closed; no correction of model-authored values, claims, or warnings."""
    errors = []
    try:
        candidate = RiskExplanationDraft.model_validate(draft.model_dump() if isinstance(draft, RiskExplanationDraft) else dict(draft))
    except (ValidationError, ValueError, TypeError):
        return ExplanationValidation(accepted=False, failure_codes=("invalid_output_schema",))
    if candidate.visit_id != request.visit_id or candidate.selected_outcome != request.selected_outcome:
        errors.append("request_mismatch")
    if not evidence_was_retrieved:
        errors.append("required_tool_not_called")
    prediction = selected_prediction(context, request) if context else None
    if candidate.prediction_id != (prediction.prediction_id if prediction else None) or candidate.prediction_run_id != (context.prediction_run_id if context else None):
        errors.append("prediction_reference_mismatch")
    if candidate.warnings != required_warnings(context, request):
        errors.append("warnings_missing_or_modified")
    reason = required_abstention(context, request)
    if tool_failed:
        reason = "evidence_unavailable"
    if candidate.status == "abstained":
        if candidate.abstention_reason != (reason or "insufficient_evidence"):
            errors.append("incorrect_abstention_reason")
        if candidate.contributing_features:
            errors.append("abstention_contains_claims")
        expected = INTRODUCTION + "\n" + ABSTENTIONS.get(candidate.abstention_reason, "")
        if candidate.narrative != expected:
            errors.append("unsupported_narrative")
    else:
        if reason or context is None:
            errors.append("explanation_requires_abstention")
        if candidate.abstention_reason is not None:
            errors.append("unexpected_abstention_reason")
        if not candidate.contributing_features:
            errors.append("no_evidence_claims")
        if context is not None:
            permitted = {c.feature_name: c for c in allowed_claims(context, request, dictionary)}
            names = [c.feature_name for c in candidate.contributing_features]
            if len(names) != len(set(names)):
                errors.append("duplicate_feature_claim")
            for claim in candidate.contributing_features:
                if claim.feature_name not in permitted:
                    errors.append("unsupported_feature")
                elif claim != permitted[claim.feature_name]:
                    errors.append("claim_or_evidence_mismatch")
        if candidate.narrative != narrative_for(candidate.contributing_features):
            errors.append("unsupported_narrative")
    return ExplanationValidation(accepted=not errors, failure_codes=tuple(dict.fromkeys(errors)))
