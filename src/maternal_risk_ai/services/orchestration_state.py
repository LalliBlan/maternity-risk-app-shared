"""Private per-request dependencies and state, never serialized to an LLM."""
from dataclasses import dataclass, field
from time import perf_counter
from uuid import uuid4

from agents import Model

from maternal_risk_ai.schemas.clinical_review import ReleasePolicy
from maternal_risk_ai.config.settings import Settings
from maternal_risk_ai.data_access.feature_dictionary import FeatureDictionary
from maternal_risk_ai.data_access.nutrition_repository import NutritionRepository
from maternal_risk_ai.schemas.agent_output import ProviderExplanation
from maternal_risk_ai.schemas.explanation_context import ExplanationContext
from maternal_risk_ai.schemas.nutrition import NutritionResponse, NutritionRoutingPolicy
from maternal_risk_ai.schemas.orchestration import ComponentExecution, EvaluationEvent, OrchestratorRequest, requested_components
from maternal_risk_ai.services.diagnostics import workflow_id as diagnostic_workflow_id, record, category_for_codes


class WorkflowBoundaryError(Exception):
    """Contains a fixed application error code only."""
    CODES = frozenset({
        "request_context_mismatch", "token_budget_exceeded", "total_tool_limit_exceeded",
        "parallel_tool_calls_rejected", "unauthorized_tool_call", "invalid_delegation_arguments",
        "specialist_execution_failed", "specialist_validation_failed", "unauthorized_delegation",
        "delegation_limit_exceeded", "source_unavailable", "delegation_order_violation",
    })

    def __init__(self, code: str):
        super().__init__(code if code in self.CODES else "workflow_boundary_failed")


@dataclass(frozen=True)
class PinnedRepository:
    context: ExplanationContext

    def get_explanation_context(self, visit_id: str, prediction_run_id: str | None = None) -> ExplanationContext:
        if visit_id != self.context.visit_id or prediction_run_id != self.context.prediction_run_id:
            raise WorkflowBoundaryError("request_context_mismatch")
        return self.context


@dataclass
class WorkflowState:
    request: OrchestratorRequest
    settings: Settings
    dictionary: FeatureDictionary
    knowledge: NutritionRepository
    policy: NutritionRoutingPolicy
    models: dict[str, Model]
    release_policy: ReleasePolicy = field(default_factory=ReleasePolicy)
    reviews: dict = field(default_factory=dict)
    review_evidence: dict = field(default_factory=dict)
    release_decisions: dict = field(default_factory=dict)
    source: ExplanationContext | None = None
    workflow_id: str = field(default_factory=diagnostic_workflow_id)
    started_at: float = field(default_factory=perf_counter)
    statuses: dict[str, ComponentExecution] = field(default_factory=dict)
    results: dict[str, ProviderExplanation | NutritionResponse] = field(default_factory=dict)
    events: list[EvaluationEvent] = field(default_factory=list)
    failure_codes: list[str] = field(default_factory=list)
    delegation_calls: int = 0
    tool_calls: int = 0
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    usage_observed: bool = False
    sdk_guardrail_checked: bool = False

    def __post_init__(self) -> None:
        for component in ("risk", "nutrition"):
            self.statuses[component] = ComponentExecution(
                agent=component, status="pending" if component in requested_components(self.request) else "not_requested",
            )

    def fail(self, code: str) -> None:
        if code not in self.failure_codes:
            self.failure_codes.append(code)

    def event(self, **values) -> None:
        self.events.append(EvaluationEvent(workflow_id=self.workflow_id, request_type=self.request.request_type, **values))
        # The model boundary has its own chronological start/end diagnostics.
        if values['phase'] != 'model':
            codes = values.get('failure_codes', ())
            record(values['agent'], values['phase'], values['status'], tool=values.get('tool'),
                reviewed_component=values.get('reviewed_component'), failure_codes=codes,
                validation_passed=values.get('guardrail_passed'), review_status=values.get('review_status'),
                duration_ms=values.get('latency_ms'), tool_calls=values.get('tool_calls', 0),
                error_category=('clinical_review_rejection' if values.get('review_status') in ('flagged', 'blocked')
                    else category_for_codes(codes) if codes else None))
