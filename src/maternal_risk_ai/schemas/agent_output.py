"""Generic agent output; deliberately contains no risk prediction fields."""
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field
from typing import Literal

from maternal_risk_ai.schemas.prediction import FrozenRecord, Identifier, Outcome, OutcomePrediction


class AgentOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent_name: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    output_text: str
    timestamp: AwareDatetime
    success: bool
    error_message: str | None = None


class ExplanationRequest(FrozenRecord):
    visit_id: Identifier
    selected_outcome: Outcome
    prediction_run_id: Identifier | None = None


class EvidenceReference(FrozenRecord):
    prediction_id: Identifier
    feature_snapshot_id: Identifier
    feature_name: Identifier
    rank: int = Field(ge=1, le=5)


class FeatureClaim(FrozenRecord):
    """LLM-proposed values must match source evidence before presentation.

    Numeric strings preserve Decimal precision and keep the wire schema simple.
    `feature_value` is a canonical source string, or null for a missing value.
    """
    feature_name: Identifier
    feature_value: str | None
    shap_value: str
    direction: Literal["increases", "decreases", "neutral"]
    shap_scale: Literal["log_odds"]
    used_mock_imputation: bool
    text: str
    evidence: EvidenceReference


WarningCode = Literal[
    "synthetic_not_validated", "association_not_causation", "log_odds_not_percentage_points",
    "top_five_partial", "derived_lineage_not_verified", "missing_features",
    "imputed_features", "incomplete_provenance", "masked_outcome", "evidence_unavailable",
]


class ExplanationWarning(FrozenRecord):
    code: WarningCode
    feature_names: tuple[str, ...]


AbstentionReason = Literal[
    "masked_outcome", "incomplete_provenance", "evidence_unavailable", "insufficient_evidence",
]


class RiskExplanationDraft(FrozenRecord):
    """Model output has NO probability or risk-category fields, at any level."""
    visit_id: Identifier
    selected_outcome: Outcome
    prediction_id: Identifier | None
    prediction_run_id: Identifier | None
    status: Literal["explained", "abstained"]
    abstention_reason: AbstentionReason | None
    narrative: str
    contributing_features: tuple[FeatureClaim, ...]
    warnings: tuple[ExplanationWarning, ...]
    is_synthetic: Literal[True]
    clinically_validated: Literal[False]


class ExecutionMetadata(FrozenRecord):
    tool_calls: int = 0
    model_calls: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float = 0
    failure_codes: tuple[str, ...] = ()
    sdk_guardrail_checked: bool = False
    application_validation_checked: bool = False


class ProviderExplanation(FrozenRecord):
    """Assembled by application code. Rejected LLM text is never returned."""
    status: Literal["explained", "abstained", "validation_failure", "execution_failure"]
    explanation: RiskExplanationDraft | None
    authoritative_prediction: OutcomePrediction | None
    warnings: tuple[ExplanationWarning, ...]
    message: str
    execution: ExecutionMetadata
    is_synthetic: Literal[True] = True
    clinically_validated: Literal[False] = False
