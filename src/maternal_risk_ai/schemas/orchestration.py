"""Application-owned workflow contracts; the coordinator only authors a receipt."""
from typing import Literal

from pydantic import Field

from maternal_risk_ai.schemas.agent_output import EvidenceReference, ProviderExplanation
from maternal_risk_ai.schemas.nutrition import NutritionResponse
from maternal_risk_ai.schemas.prediction import FrozenRecord, Identifier, Outcome, OutcomePrediction
from maternal_risk_ai.schemas.clinical_review import ClinicalReviewResult, ReleaseDecision, ReviewCategory
from maternal_risk_ai.schemas.diagnostics import DiagnosticEvent

Component = Literal["risk", "nutrition"]
Workflow = Literal["risk_explanation", "nutrition", "combined"]
ComponentStatus = Literal["not_requested", "pending", "running", "completed", "abstained", "failed", "not_run"]


class OrchestratorRequest(FrozenRecord):
    visit_id: Identifier
    prediction_run_id: Identifier | None = None
    request_type: Workflow
    selected_outcome: Outcome
    is_synthetic: Literal[True]


def requested_components(request: OrchestratorRequest) -> tuple[Component, ...]:
    return {"risk_explanation": ("risk",), "nutrition": ("nutrition",), "combined": ("risk", "nutrition")}[request.request_type]


class OrchestratorReceipt(FrozenRecord):
    """No prose, clinical content, prediction fields, or specialist payloads."""
    delegated_components: tuple[Component, ...]
    status: Literal["delegation_finished"]


class ComponentExecution(FrozenRecord):
    agent: Component
    status: ComponentStatus
    validation_passed: bool = False
    abstention_reason: str | None = None
    failure_codes: tuple[str, ...] = ()


class EvaluationEvent(FrozenRecord):
    """Safe to export: no visit IDs, source records, prompts, or exception text."""
    workflow_id: str
    agent: Literal["orchestrator", "risk", "nutrition", "clinical_review"]
    agent_version: str = 'milestone-5-v1'
    model_version: str | None = None
    reserved_cost_usd: float | None = None
    request_type: Workflow | None = None
    reviewed_component: Component | None = None
    review_status: Literal['passed', 'flagged', 'blocked', 'source_verified'] | None = None
    guardrail_passed: bool | None = None
    finding_categories: tuple[ReviewCategory, ...] = ()
    finding_severities: tuple[Literal['low', 'moderate', 'high', 'critical'], ...] = ()
    abstention_reasons: tuple[str, ...] = ()
    estimated_cost_usd: float | None = None
    cost_basis: Literal['unavailable', 'configured_rates'] = 'unavailable'
    phase: Literal["model", "delegation", "validation", "workflow", "review", "release", "api"]
    tool: Literal["run_risk_explanation", "run_nutrition_education", "get_explanation_context", "get_nutrition_reference", "get_clinical_review_evidence"] | None = None
    status: Literal["completed", "partially_completed", "abstained", "failed"]
    tool_calls: int = Field(default=0, ge=0)
    model_calls: int = Field(default=0, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    latency_ms: float = Field(default=0, ge=0)
    failure_codes: tuple[str, ...] = ()


class WorkflowExecution(FrozenRecord):
    diagnostics: tuple[DiagnosticEvent, ...] = ()
    diagnostic_storage_status: Literal['disabled', 'saved', 'failed'] = 'disabled'
    workflow_id: str
    model_calls: int = Field(ge=0)
    delegation_calls: int = Field(ge=0)
    total_tool_calls: int = Field(ge=0)
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: float = Field(ge=0)
    failure_codes: tuple[str, ...]
    sdk_guardrail_checked: bool
    application_validation_checked: bool
    events: tuple[EvaluationEvent, ...]


class NutritionEvidenceReference(FrozenRecord):
    document_id: str
    source_version: str
    recommendation_ids: tuple[str, ...]
    citation_ids: tuple[str, ...]


class OrchestratorResponse(FrozenRecord):
    """Also the terminal, request-scoped workflow snapshot. No persisted memory."""
    visit_id: Identifier
    prediction_run_id: Identifier | None
    selected_outcome: Outcome
    request_type: Workflow
    is_synthetic: Literal[True] = True
    clinically_validated: Literal[False] = False
    authoritative_prediction: OutcomePrediction | None
    risk_explanation: ProviderExplanation | None
    nutrition: NutritionResponse | None
    agent_statuses: tuple[ComponentExecution, ...]
    abstention_reasons: tuple[str, ...]
    validation_warnings: tuple[str, ...]
    shap_evidence: tuple[EvidenceReference, ...]
    nutrition_evidence: tuple[NutritionEvidenceReference, ...]
    execution: WorkflowExecution
    status: Literal["completed", "partially_completed", "abstained", "failed"]
    clinical_reviews: tuple[ClinicalReviewResult, ...] = ()
    release_decisions: tuple[ReleaseDecision, ...] = ()
