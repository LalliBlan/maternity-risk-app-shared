"""Immutable, serializable evidence contracts for future function tools."""
from datetime import date
from decimal import Decimal
from typing import Literal, Self

from pydantic import AwareDatetime, Field, model_validator

from maternal_risk_ai.schemas.prediction import (
    FrozenRecord, Identifier, OUTCOMES, OutcomePrediction, Scalar,
)


class FeatureValue(FrozenRecord):
    name: Identifier
    value: Scalar


class PregnancyEvidence(FrozenRecord):
    patient_id: Identifier
    pregnancy_id: Identifier
    baseline_recorded_at: AwareDatetime
    pregnancy_start_date: date
    values: tuple[FeatureValue, ...]


class VisitEvidence(FrozenRecord):
    visit_id: Identifier
    pregnancy_id: Identifier
    visit_started_at: AwareDatetime
    feature_cutoff_at: AwareDatetime
    gestational_age_days: int = Field(ge=0, strict=True)
    gestational_age_weeks: Decimal = Field(ge=0)
    values: tuple[FeatureValue, ...]


class ObservationProvenance(FrozenRecord):
    feature_name: Identifier
    provenance_status: Literal["present", "missing_record"]
    measurement_missing: bool
    observation_id: Identifier | None = None
    measured_at: AwareDatetime | None = None
    available_at: AwareDatetime | None = None
    unit: str | None = None
    missing_reason: str | None = None


class Completeness(FrozenRecord):
    status: Literal["complete", "incomplete_provenance"]
    expected_provenance_records: int
    present_provenance_records: int
    missing_provenance_features: tuple[str, ...]
    missing_measurement_features: tuple[str, ...]
    missing_snapshot_features: tuple[str, ...]
    imputed_driver_features: tuple[str, ...]
    policy: Literal["reject", "flag"]
    measurement_values_checked_as_of_cutoff: Literal[True] = True


class ExplanationContext(FrozenRecord):
    """Evidence only: no future labels, diagnosis inference, or generated advice.

    `complete` refers to measurement provenance coverage, not clinical completeness.
    Tuple records avoid nested mutable dictionaries in frozen Pydantic models.
    """
    patient_id: Identifier
    pregnancy_id: Identifier
    visit_id: Identifier
    prediction_run_id: Identifier
    feature_snapshot_id: Identifier
    feature_schema_version: Identifier
    feature_cutoff_at: AwareDatetime
    gestational_age_days: int = Field(ge=0, strict=True)
    gestational_age_weeks: Decimal = Field(ge=0)
    pregnancy: PregnancyEvidence
    visit: VisitEvidence
    feature_values: tuple[FeatureValue, ...]
    predictions: tuple[OutcomePrediction, ...]
    observation_provenance: tuple[ObservationProvenance, ...]
    completeness: Completeness
    is_synthetic: Literal[True] = True
    clinically_validated: Literal[False] = False
    explanation_limitations: tuple[str, ...] = (
        "Synthetic mock predictions and simulated contributions, not clinically validated.",
        "Contributions are associations in log odds, not causal effects or percentage points.",
        "Top five drivers omit other inputs; retain supplied baseline and residual.",
        "Imputed raw values are missing measurements, not observed clinical findings.",
        "Derived feature values are supplied snapshots, not independently recomputed here.",
    )

    @model_validator(mode="after")
    def check_context_links(self) -> Self:
        if len(self.predictions) != 4 or {p.outcome_name for p in self.predictions} != set(OUTCOMES):
            raise ValueError("Exactly four distinct outcome records are required")
        if (self.pregnancy.patient_id, self.pregnancy.pregnancy_id) != (self.patient_id, self.pregnancy_id):
            raise ValueError("Pregnancy identifiers do not match context")
        if (self.visit.visit_id, self.visit.pregnancy_id, self.visit.feature_cutoff_at,
            self.visit.gestational_age_days, self.visit.gestational_age_weeks) != (
            self.visit_id, self.pregnancy_id, self.feature_cutoff_at,
            self.gestational_age_days, self.gestational_age_weeks,
        ):
            raise ValueError("Visit does not match context")
        if self.pregnancy.baseline_recorded_at > self.feature_cutoff_at or self.visit.visit_started_at > self.feature_cutoff_at:
            raise ValueError("Baseline or visit is later than cutoff")
        for p in self.predictions:
            if (p.visit_id, p.pregnancy_id, p.prediction_run_id, p.feature_snapshot_id,
                p.feature_cutoff_at, p.gestational_age_days) != (
                self.visit_id, self.pregnancy_id, self.prediction_run_id, self.feature_snapshot_id,
                self.feature_cutoff_at, self.gestational_age_days,
            ):
                raise ValueError("Prediction does not match context")
        for fields in (self.feature_values, self.pregnancy.values, self.visit.values):
            if len({f.name for f in fields}) != len(fields):
                raise ValueError("Duplicate feature name")
        return self

    def feature(self, name: str) -> Scalar:
        """Return one supplied snapshot value; absent names are not null values."""
        for field in self.feature_values:
            if field.name == name:
                return field.value
        raise KeyError(name)
