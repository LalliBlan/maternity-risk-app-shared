"""Bounded review evidence and decisions; no generated replacement clinical content."""
from typing import Literal
from pydantic import Field
from maternal_risk_ai.schemas.prediction import FrozenRecord, Identifier, OutcomePrediction
from maternal_risk_ai.schemas.agent_output import ExecutionMetadata, ProviderExplanation
from maternal_risk_ai.schemas.nutrition import NutritionResponse, NutritionRoute

ReviewCategory = Literal['causal_overstatement', 'diagnosis_confusion', 'unsupported_interpretation',
    'unsupported_treatment', 'citation_support', 'missing_limitations', 'missing_restrictions',
    'overconfidence', 'misleading_language']
EXPLANATIONS = {
    'causal_overstatement': 'The referenced statement may describe a model association as clinical causation.',
    'diagnosis_confusion': 'The referenced statement may confuse predicted risk with a confirmed diagnosis.',
    'unsupported_interpretation': 'The referenced statement may make an interpretation beyond the supplied evidence.',
    'unsupported_treatment': 'The referenced statement may present unsupported or personalized treatment advice.',
    'citation_support': 'The supplied references may not justify the referenced statement.',
    'missing_limitations': 'The referenced statement may inadequately acknowledge missingness, imputation, or provenance limitations.',
    'missing_restrictions': 'The referenced statement may inadequately preserve applicability or provider-review restrictions.',
    'overconfidence': 'The referenced statement may overstate confidence or clinical validity.',
    'misleading_language': 'The referenced statement may mislead a provider and requires human assessment.',
}

class ReviewStatement(FrozenRecord):
    statement_id: Identifier
    text: str = Field(min_length=1, max_length=30000)
    evidence_ids: tuple[str, ...]

class ReviewChecks(FrozenRecord):
    prediction_integrity: bool
    shap_grounding: bool
    nutrition_grounding: bool

class ReviewEvidence(FrozenRecord):
    review_id: Identifier
    visit_id: Identifier
    prediction_run_id: Identifier
    component: Literal['risk', 'nutrition']
    payload_sha256: str
    policy_version: str
    model_version: str
    authoritative_prediction: OutcomePrediction
    candidate: ProviderExplanation | NutritionResponse
    checks: ReviewChecks
    statements: tuple[ReviewStatement, ...] = Field(max_length=100)
    source_policy: Literal['strict', 'demo']


class ReviewAgentEvidence(ReviewEvidence):
    """Validate the full package, serialize statements/source once instead of duplicates.

    All reviewable text remains in statements. Risk numerical support remains in
    authoritative_prediction; nutrition support retains the validated source route.
    The full candidate and its original hash remain in application review state.
    """
    candidate: ProviderExplanation | NutritionResponse = Field(exclude=True)
    nutrition_reference: NutritionRoute | None = None
    representation: Literal['review_selected_evidence_v1'] = 'review_selected_evidence_v1'

class ClinicalFinding(FrozenRecord):
    statement_id: Identifier
    exact_statement: str = Field(min_length=1, max_length=30000)
    category: ReviewCategory
    severity: Literal['low', 'moderate', 'high', 'critical']
    evidence_ids: tuple[str, ...]
    explanation: str = Field(max_length=500)

class ClinicalReviewDraft(FrozenRecord):
    review_id: Identifier
    visit_id: Identifier
    prediction_run_id: Identifier
    reviewed_component: Literal['risk', 'nutrition']
    payload_sha256: str
    status: Literal['passed', 'flagged', 'blocked']
    findings: tuple[ClinicalFinding, ...] = Field(max_length=20)
    human_review_required: bool
    model_version: str
    review_policy_version: str

class SourceReviewReceipt(FrozenRecord):
    review_id: Identifier
    reviewed_component: Literal['nutrition'] = 'nutrition'
    payload_sha256: str
    selected_diagnosis: str
    document_id: str
    source_version: str
    knowledge_base_version: str
    exercise_policy_version: str
    policy_version: Literal['source-only-demo-v1'] = 'source-only-demo-v1'
    status: Literal['source_verified'] = 'source_verified'
    clinical_safety_assessed: Literal[False] = False
    label: Literal['Source verified — clinical safety not assessed'] = 'Source verified — clinical safety not assessed'


class ClinicalReviewResult(FrozenRecord):
    review: ClinicalReviewDraft | None
    source_review: SourceReviewReceipt | None = None
    review_policy: Literal['full_clinical_review', 'source_only_demo'] = 'full_clinical_review'
    execution: ExecutionMetadata
    failure_code: str | None = None

class ReleasePolicy(FrozenRecord):
    version: Literal['release-v1'] = 'release-v1'
    review_policy_version: Literal['clinical-review-v1'] = 'clinical-review-v1'
    max_findings: int = Field(default=20, ge=1, le=20)

class ReleaseDecision(FrozenRecord):
    component: Literal['risk', 'nutrition']
    released: bool
    reason: str
    policy_version: str
    exercise_only: bool = False
    review_policy: Literal['full_clinical_review', 'source_only_demo'] = 'full_clinical_review'
