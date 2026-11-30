"""Live-run envelopes keep synthetic case references separate from reusable telemetry."""
from decimal import Decimal
from typing import Literal
from maternal_risk_ai.schemas.prediction import FrozenRecord
from maternal_risk_ai.schemas.orchestration import EvaluationEvent, OrchestratorResponse
from maternal_risk_ai.config.agent_models import AgentName, ModelPrice

LiveMode = Literal['risk', 'nutrition', 'review', 'orchestrator']

class AgentCostConfiguration(ModelPrice):
    agent: AgentName
    model: str


class LiveCostSummary(FrozenRecord):
    configured_model: str
    pricing_as_of: str
    input_usd_per_million: Decimal | None
    output_usd_per_million: Decimal | None
    agent_pricing: tuple[AgentCostConfiguration, ...] = ()
    max_cost_usd: Decimal
    observed_estimated_cost_usd: Decimal
    accounted_cost_usd: Decimal
    unknown_usage_reserved_usd: Decimal
    model_calls: int
    input_tokens: int
    output_tokens: int
    failure_codes: tuple[str, ...]
    basis: Literal['configured_rates_full_input_no_cache_discount'] = 'configured_rates_full_input_no_cache_discount'

class SyntheticCaseReference(FrozenRecord):
    workflow_id: str
    visit_id: str
    prediction_run_id: str
    selected_outcome: str
    is_synthetic: Literal[True] = True

class LiveExecutionResult(FrozenRecord):
    workflow_id: str
    mode: LiveMode
    response: OrchestratorResponse
    case_reference: SyntheticCaseReference
    cost: LiveCostSummary
    events: tuple[EvaluationEvent, ...]
