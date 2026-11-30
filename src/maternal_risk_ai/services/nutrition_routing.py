"""Explicit diagnosis routing only; no probability ranking or risk reclassification."""
from maternal_risk_ai.data_access.nutrition_repository import NutritionRepository
from maternal_risk_ai.data_access.repository import RepositoryError
from maternal_risk_ai.schemas.explanation_context import ExplanationContext
from maternal_risk_ai.schemas.nutrition import (
    NutritionItem, NutritionRequest, NutritionRoute, NutritionRoutingPolicy,
)


def route_nutrition(
    request: NutritionRequest, context: ExplanationContext,
    knowledge: NutritionRepository, policy: NutritionRoutingPolicy,
) -> NutritionRoute:
    if context.visit_id != request.visit_id or (request.prediction_run_id is not None and context.prediction_run_id != request.prediction_run_id):
        raise RepositoryError("Nutrition request does not match prediction context")
    prediction = next(p for p in context.predictions if p.outcome_name == request.selected_diagnosis)
    clinical_context = {
        "scored": "predicted_risk", "already_diagnosed": "already_diagnosed", "not_applicable": "not_applicable",
    }[prediction.prediction_status]
    version = next((v.source_version for v in policy.source_versions if v.diagnosis == request.selected_diagnosis), None)
    source, reference_failure = knowledge.select(request.selected_diagnosis, version)
    reason = None
    if policy.mode != "explicit":
        reason = "routing_policy_not_enabled"
    elif request.selected_diagnosis not in policy.allowed_diagnoses:
        reason = "diagnosis_not_enabled"
    elif clinical_context == "not_applicable":
        reason = "inapplicable_outcome"
    elif context.completeness.status != "complete":
        reason = "incomplete_provenance"
    elif reference_failure:
        reason = reference_failure

    warnings = ["synthetic_prediction_context", "general_education_not_personalized_treatment",
                "patient_specific_applicability_requires_provider_review"]
    if clinical_context == "predicted_risk":
        warnings.append("predicted_risk_is_not_a_diagnosis")
    elif clinical_context == "already_diagnosed":
        warnings.append("diagnosed_condition_has_no_active_risk_score")
    else:
        warnings.append("outcome_inapplicable_no_guidance")
    if knowledge.approval_scope == "test_only":
        warnings.append("test_only_approval_not_clinical_authorization")
    if knowledge.source_policy == 'demo':
        warnings.extend(('exercise_only_not_clinically_validated', 'citations_externally_unverified',
            'exercise_applicability_not_clinically_reviewed', 'original_source_clinically_unapproved'))
    recommendations = []
    conditions = ()
    citations = ()
    # Strict mode never releases unapproved content. Explicit local demo mode
    # uses separately bound exercise permissions and preserves original labels.
    if source is not None and reference_failure is None and reason is None:
        conditions = source.review_conditions
        features = {f.name: f.value for f in context.feature_values}
        exercise = knowledge.demo_permissions(source) if knowledge.source_policy == 'demo' else None
        permissions = set(exercise or ()) if knowledge.source_policy == 'demo' else set(source.approval.permitted_recommendation_ids)
        for rec in source.recommendations:
            if rec.recommendation_id not in permissions:
                continue
            contexts = exercise.get(rec.recommendation_id, ()) if exercise is not None else rec.applicable_contexts
            if rec.applicable_contexts and exercise is not None:
                contexts = tuple(c for c in contexts if c in rec.applicable_contexts)
            if clinical_context not in contexts:
                warnings.append(f"context_not_applicable:{rec.recommendation_id}")
                continue
            if any(features.get(rule.feature_name) is not rule.expected_value for rule in rec.feature_requirements):
                warnings.append(f"applicability_condition_unmet_or_unknown:{rec.recommendation_id}")
                continue
            recommendations.append(NutritionItem(
                recommendation_id=rec.recommendation_id, text=rec.text,
                document_id=source.document_id, source_version=source.source_version,
                source_locator=rec.source_locator, citation_ids=rec.citation_ids,
                evidence_characterization=rec.evidence_characterization, education_only=True,
            ))
        used_citations = {c for rec in recommendations for c in rec.citation_ids}
        citations = tuple(c for c in source.citations if c.citation_id in used_citations)
        if not recommendations:
            reason = "no_applicable_recommendation"
    if reason:
        warnings.append(reason)
    return NutritionRoute(
        source_policy=knowledge.source_policy, exercise_policy_version='nutrition-exercise-v1' if knowledge.source_policy == 'demo' else None,
        visit_id=request.visit_id, selected_diagnosis=request.selected_diagnosis,
        prediction_id=prediction.prediction_id, prediction_run_id=context.prediction_run_id,
        clinical_context=clinical_context, prediction_status=prediction.prediction_status,
        masking_reason=prediction.status_reason, policy_version=policy.version,
        knowledge_base_version=knowledge.version, approval_scope=knowledge.approval_scope,
        document_id=source.document_id if source else None, source_version=source.source_version if source else None,
        approval_status=source.approval.status if source else "unavailable", abstention_reason=reason,
        warnings=tuple(warnings), review_conditions=conditions,
        recommendations=tuple(recommendations), citations=citations,
    )
