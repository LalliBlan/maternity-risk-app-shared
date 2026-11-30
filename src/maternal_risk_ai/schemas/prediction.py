"""Model-owned prediction records and future SHAP explanation contracts."""
from enum import Enum
from typing import Self
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator
from decimal import Decimal
from typing import Annotated, Literal
from pydantic import StringConstraints


class RiskCategory(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class RiskPrediction(BaseModel):
    """Store model output; category assignment belongs to the future ML layer."""
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    prediction_id: str = Field(min_length=1)
    visit_id: str = Field(min_length=1)
    predicted_probability: float = Field(ge=0, le=1)
    risk_category: RiskCategory
    model_version: str = Field(min_length=1)
    prediction_timestamp: AwareDatetime


class ContributionDirection(str, Enum):
    INCREASES_RISK = "INCREASES_RISK"
    DECREASES_RISK = "DECREASES_RISK"
    NEUTRAL = "NEUTRAL"


class SHAPFeatureContribution(BaseModel):
    """Sign describes model-output direction relative to its explanation baseline.

    The future explainer must document output scale (e.g. probability or log odds)
    and positive outcome. Contributions are not causal effects or absolute risks.
    """
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    feature_name: str = Field(min_length=1)
    feature_value: float | str | bool | None
    shap_value: float
    direction: ContributionDirection

    @model_validator(mode="after")
    def validate_direction(self) -> Self:
        expected = (
            ContributionDirection.INCREASES_RISK if self.shap_value > 0 else
            ContributionDirection.DECREASES_RISK if self.shap_value < 0 else
            ContributionDirection.NEUTRAL
        )
        if self.direction != expected:
            raise ValueError("direction must match the sign of shap_value")
        return self


# Keep the original single-output contracts above for existing interfaces/tests.
# These distinct contracts match the longitudinal fixture's exact vocabulary.
Identifier = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
Outcome = Literal["gdm", "preeclampsia", "emergency_cesarean", "lga_macrosomia"]
Scalar = Decimal | int | bool | str | None
OUTCOMES = ("gdm", "preeclampsia", "emergency_cesarean", "lga_macrosomia")


class FrozenRecord(BaseModel):
    """No mutable collection fields; Decimal retains CSV numeric precision."""
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class SuppliedSHAPContribution(FrozenRecord):
    """Supplied association on the stated scale, never a causal effect.

    A null feature_value with used_mock_imputation=True is not an observation.
    No model input value is invented to replace it.
    """
    prediction_id: Identifier
    feature_snapshot_id: Identifier
    outcome_name: Outcome
    rank: int = Field(ge=1, le=5, strict=True)
    feature_name: Identifier
    feature_value: Scalar
    shap_value: Decimal
    shap_scale: Literal["log_odds"]
    direction: Literal["increases", "decreases", "neutral"]
    used_mock_imputation: bool = Field(strict=True)
    explanation_source: Identifier
    is_synthetic: Literal[True]

    @model_validator(mode="after")
    def check_direction_and_missingness(self) -> Self:
        expected = "increases" if self.shap_value > 0 else "decreases" if self.shap_value < 0 else "neutral"
        if self.direction != expected:
            raise ValueError("Contribution direction contradicts supplied sign")
        if self.used_mock_imputation != (self.feature_value is None):
            raise ValueError("Imputation flag contradicts raw feature missingness")
        return self


class OutcomePrediction(FrozenRecord):
    """Exact model-owned values; categories are never calculated here.

    This contract intentionally accepts only the current synthetic fixture format.
    Decimal values serialize as JSON strings to avoid rounding in downstream tools.
    """
    prediction_id: Identifier
    prediction_run_id: Identifier
    visit_id: Identifier
    pregnancy_id: Identifier
    feature_snapshot_id: Identifier
    model_version: Identifier
    preprocessing_version: Identifier
    calibration_version: Identifier
    threshold_config_version: Identifier
    outcome_name: Outcome
    predicted_probability: Decimal | None = Field(ge=0, le=1)
    risk_category: Literal["Low", "Medium", "High"] | None
    prediction_status: Literal["scored", "already_diagnosed", "not_applicable"]
    prediction_timestamp: AwareDatetime
    feature_cutoff_at: AwareDatetime
    gestational_age_days: int = Field(ge=0, strict=True)
    status_reason: Identifier | None
    prediction_source: Literal["synthetic_mock"]
    is_synthetic: Literal[True]
    explanation_source: Identifier
    base_value_logit: Decimal | None
    other_features_contribution_logit: Decimal | None
    model_input_features: tuple[Identifier, ...]
    top_5_shap: tuple[SuppliedSHAPContribution, ...]

    @model_validator(mode="after")
    def check_output_contract(self) -> Self:
        if self.prediction_timestamp < self.feature_cutoff_at:
            raise ValueError("Prediction precedes feature cutoff")
        if self.prediction_status == "scored":
            if self.predicted_probability is None or self.risk_category is None:
                raise ValueError("Scored output requires probability and category")
            if self.status_reason is not None:
                raise ValueError("Scored output cannot have a masking reason")
            if len(self.top_5_shap) != 5 or not self.model_input_features:
                raise ValueError("Scored fixture requires five drivers and model inputs")
            if self.base_value_logit is None or self.other_features_contribution_logit is None:
                raise ValueError("Scored fixture requires supplied baseline and residual")
        elif any(x is not None for x in (
            self.predicted_probability, self.risk_category,
            self.base_value_logit, self.other_features_contribution_logit,
        )) or self.top_5_shap or self.model_input_features:
            raise ValueError("Masked output must have null scores and no explanations")
        if len(set(self.model_input_features)) != len(self.model_input_features):
            raise ValueError("Duplicate model input feature")
        if tuple(d.rank for d in self.top_5_shap) != tuple(range(1, len(self.top_5_shap) + 1)):
            raise ValueError("Driver ranks must be contiguous and ordered")
        if len({d.feature_name for d in self.top_5_shap}) != len(self.top_5_shap):
            raise ValueError("Duplicate driver feature")
        magnitudes = tuple(abs(d.shap_value) for d in self.top_5_shap)
        if magnitudes != tuple(sorted(magnitudes, reverse=True)):
            raise ValueError("Drivers must be ranked by supplied absolute contribution")
        for d in self.top_5_shap:
            if (d.prediction_id, d.feature_snapshot_id, d.outcome_name, d.explanation_source) != (
                self.prediction_id, self.feature_snapshot_id, self.outcome_name, self.explanation_source,
            ) or d.feature_name not in self.model_input_features:
                raise ValueError("Driver does not belong to this prediction")
        return self
