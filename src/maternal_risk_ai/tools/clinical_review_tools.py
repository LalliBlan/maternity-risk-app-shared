"""Read-only review package; deterministic checks reuse existing validators."""
from dataclasses import dataclass
from maternal_risk_ai.config.agent_models import agent_model_name
import hashlib
import json
from uuid import uuid4
from agents import RunContextWrapper, function_tool
from maternal_risk_ai.guardrails.prediction_integrity import assert_prediction_unchanged
from maternal_risk_ai.guardrails.orchestration_validation import validate_specialist
from maternal_risk_ai.schemas.clinical_review import ReviewChecks, ReviewEvidence, ReviewStatement, ReviewAgentEvidence
from maternal_risk_ai.services.diagnostics import observed_tool


def payload_digest(candidate) -> str:
    return hashlib.sha256(candidate.model_dump_json().encode()).hexdigest()


def verify_prediction_integrity(candidate, source) -> bool:
    try:
        assert_prediction_unchanged(source, candidate.authoritative_prediction)
        return True
    except Exception:
        return False


def verify_component_evidence(component, candidate, state) -> bool:
    try:
        validate_specialist(component, candidate, state)
        return True
    except Exception:
        return False


def build_review_evidence(component, candidate, state) -> ReviewEvidence:
    source = next(p for p in state.source.predictions if p.outcome_name == state.request.selected_outcome)
    grounded = verify_component_evidence(component, candidate, state)
    statements = []
    def add(name, text, refs=()):
        statements.append(ReviewStatement(statement_id=f'{component}:{name}', text=text, evidence_ids=tuple(refs)))
    if component == 'risk':
        draft = candidate.explanation
        refs = tuple(f'{c.evidence.prediction_id}:{c.evidence.feature_snapshot_id}:{c.evidence.feature_name}:{c.evidence.rank}' for c in draft.contributing_features)
        add('narrative', draft.narrative, refs)
        for i, claim in enumerate(draft.contributing_features):
            add(f'claim:{i}', claim.text, (refs[i],))
        add('warnings', json.dumps([w.model_dump() for w in candidate.warnings], sort_keys=True))
    else:
        draft = candidate.output
        add('narrative', draft.narrative, tuple(c.citation_id for c in draft.citations))
        for rec in draft.recommendations:
            add(f'recommendation:{rec.recommendation_id}', rec.text, rec.citation_ids)
        for condition in draft.conditions_requiring_provider_review:
            add(f'restriction:{condition.restriction_id}', condition.text)
        add('warnings', json.dumps(draft.missing_evidence_warnings))
    package = ReviewEvidence(review_id=str(uuid4()), visit_id=state.request.visit_id,
        prediction_run_id=state.request.prediction_run_id, component=component,
        payload_sha256=payload_digest(candidate), policy_version='clinical-review-v1',
        model_version=agent_model_name(state.settings, 'clinical_review') or 'injected-model', authoritative_prediction=source,
        candidate=candidate, checks=ReviewChecks(prediction_integrity=verify_prediction_integrity(candidate, source),
            shap_grounding=grounded if component == 'risk' else True,
            nutrition_grounding=grounded if component == 'nutrition' else True),
        statements=tuple(statements), source_policy=state.settings.nutrition_source_policy)
    if len(package.model_dump_json().encode()) > 150000:
        raise ValueError('review_package_too_large')
    return package


@dataclass
class ClinicalReviewContext:
    evidence: ReviewEvidence
    compact_evidence: bool = True
    tool_calls: int = 0
    sdk_guardrail_checked: bool = False


@function_tool(failure_error_function=None)
@observed_tool('clinical_review', 'get_clinical_review_evidence')
def get_clinical_review_evidence(context: RunContextWrapper[ClinicalReviewContext]) -> str:
    """Retrieve the pinned immutable package and deterministic integrity/grounding checks."""
    state = context.context
    state.tool_calls += 1
    if state.tool_calls > 1:
        raise ValueError('review_tool_limit')
    if not state.compact_evidence:
        return state.evidence.model_dump_json()
    package = state.evidence
    return ReviewAgentEvidence(**package.model_dump(),
        nutrition_reference=package.candidate.route if package.component=='nutrition' else None).model_dump_json()
