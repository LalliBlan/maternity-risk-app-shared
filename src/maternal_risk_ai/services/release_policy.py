"""Deterministic, versioned release decisions; a model cannot authorize release."""
from maternal_risk_ai.schemas.clinical_review import ReleaseDecision, ReleasePolicy
from maternal_risk_ai.guardrails.clinical_safety_validation import validate_clinical_review
from maternal_risk_ai.tools.clinical_review_tools import payload_digest, verify_component_evidence
from maternal_risk_ai.services.diagnostics import record, category_for_codes


def decide_release(component, candidate, review_result, evidence, state, policy=None):
    record(component, 'release', 'started')
    policy = policy or ReleasePolicy()
    reason = 'released'
    if not verify_component_evidence(component, candidate, state):
        reason = 'deterministic_validation_failed'
    elif not all(evidence.checks.model_dump().values()):
        reason = 'deterministic_validation_failed'
    elif evidence.payload_sha256 != payload_digest(candidate):
        reason = 'review_payload_mismatch'
    elif component == 'nutrition' and state.settings.nutrition_review_policy == 'source_only_demo':
        from maternal_risk_ai.services.source_review import validate_source_review
        if evidence.policy_version != policy.review_policy_version:
            reason = 'review_policy_mismatch'
        elif not validate_source_review(review_result,candidate,evidence,state):
            reason = 'source_review_validation_failed'
    elif review_result is not None and (review_result.source_review is not None or review_result.review_policy != 'full_clinical_review'):
        reason = 'review_policy_mismatch'
    elif review_result is None or review_result.failure_code or review_result.review is None:
        reason = 'clinical_review_unavailable'
    elif (not review_result.execution.application_validation_checked or review_result.execution.failure_codes
            or review_result.execution.model_calls < 1) or not validate_clinical_review(
            review_result.review, evidence, tool_calls=review_result.execution.tool_calls):
        reason = 'invalid_clinical_review'
    elif evidence.policy_version != policy.review_policy_version or len(review_result.review.findings) > policy.max_findings:
        reason = 'review_policy_mismatch'
    elif review_result.review.status != 'passed' or review_result.review.human_review_required:
        reason = 'clinical_review_requires_human'
    demo = component == 'nutrition' and state.settings.nutrition_source_policy == 'demo'
    if demo and (state.settings.app_env not in ('local', 'test', 'development') or
            'exercise_only_not_clinically_validated' not in candidate.output.missing_evidence_warnings):
        reason = 'demo_release_rejected'
    record(component, 'release', 'completed' if reason == 'released' else 'failed',
        released=reason == 'released', exercise_only=demo, failure_codes=() if reason == 'released' else (reason,),
        error_category=category_for_codes((reason,)) if reason != 'released' else None)
    source_only = component == 'nutrition' and state.settings.nutrition_review_policy == 'source_only_demo'
    return ReleaseDecision(component=component, released=reason == 'released',
        reason='source_verified_clinical_safety_not_assessed' if source_only and reason=='released' else reason,
        policy_version=policy.version, exercise_only=demo,
        review_policy='source_only_demo' if source_only else 'full_clinical_review')
