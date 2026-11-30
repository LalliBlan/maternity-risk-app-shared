"""Validate review identity, exact statement references, and decision consistency."""
from maternal_risk_ai.schemas.clinical_review import ClinicalReviewDraft, EXPLANATIONS
from maternal_risk_ai.services.diagnostics import observed_validation


@observed_validation('clinical_review')
def validate_clinical_review(output, evidence, *, tool_calls: int) -> bool:
    try:
        draft = ClinicalReviewDraft.model_validate(output.model_dump())
        if tool_calls != 1:
            return False
        for field, expected in {
            'review_id': evidence.review_id, 'visit_id': evidence.visit_id,
            'prediction_run_id': evidence.prediction_run_id, 'reviewed_component': evidence.component,
            'payload_sha256': evidence.payload_sha256, 'model_version': evidence.model_version,
            'review_policy_version': evidence.policy_version,
        }.items():
            if getattr(draft, field) != expected:
                return False
        statements = {s.statement_id: s for s in evidence.statements}
        seen = set()
        for finding in draft.findings:
            statement = statements.get(finding.statement_id)
            key = (finding.statement_id, finding.category)
            if statement is None or key in seen or finding.exact_statement != statement.text:
                return False
            seen.add(key)
            if finding.evidence_ids != statement.evidence_ids or finding.explanation != EXPLANATIONS[finding.category]:
                return False
        deterministic_failure = not all(evidence.checks.model_dump().values())
        expected_status = ('blocked' if deterministic_failure or any(f.severity in ('high', 'critical') for f in draft.findings)
            else 'flagged' if draft.findings else 'passed')
        return draft.status == expected_status and draft.human_review_required == (expected_status != 'passed')
    except Exception:
        return False
