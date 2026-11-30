"""Selected-outcome projection for the LLM; full evidence stays in request state."""
from decimal import Decimal
from typing import Literal
from pydantic import AwareDatetime, model_validator

from maternal_risk_ai.schemas.explanation_context import (
    ExplanationContext, FeatureValue, ObservationProvenance, Completeness,
)
from maternal_risk_ai.schemas.prediction import FrozenRecord, Identifier, Outcome, OutcomePrediction


class RiskAgentEvidence(FrozenRecord):
    representation: Literal['selected_outcome_v1'] = 'selected_outcome_v1'
    visit_id: Identifier
    prediction_run_id: Identifier
    feature_snapshot_id: Identifier
    feature_schema_version: Identifier
    feature_cutoff_at: AwareDatetime
    gestational_age_days: int
    gestational_age_weeks: Decimal
    selected_outcome: Outcome
    predictions: tuple[OutcomePrediction]  # Exactly one, without changing its schema.
    feature_values: tuple[FeatureValue, ...]
    observation_provenance: tuple[ObservationProvenance, ...]
    completeness: Completeness  # Full-context completeness must not become "complete" by filtering.
    explanation_limitations: tuple[str, ...]
    is_synthetic: Literal[True] = True
    clinically_validated: Literal[False] = False

    @model_validator(mode='after')
    def check_selected_evidence(self):
        p = self.predictions[0]
        if (p.outcome_name, p.visit_id, p.prediction_run_id, p.feature_snapshot_id,
                p.feature_cutoff_at, p.gestational_age_days) != (
                self.selected_outcome, self.visit_id, self.prediction_run_id,
                self.feature_snapshot_id, self.feature_cutoff_at, self.gestational_age_days):
            raise ValueError('Selected prediction does not match evidence scope')
        values = {f.name: f.value for f in self.feature_values}
        drivers = {d.feature_name: d.feature_value for d in p.top_5_shap}
        missing = set(drivers) - set(values)
        if (len(values) != len(self.feature_values)
                or any(name not in drivers or value != drivers[name] for name, value in values.items())
                or not missing <= set(self.completeness.missing_snapshot_features)):
            raise ValueError('Selected feature values do not match supplied SHAP drivers')
        if any(row.feature_name not in drivers for row in self.observation_provenance):
            raise ValueError('Unrelated provenance in selected evidence')
        return self

    @classmethod
    def from_context(cls, context: ExplanationContext, outcome: Outcome):
        p = next(p for p in context.predictions if p.outcome_name == outcome)
        names = {d.feature_name for d in p.top_5_shap}
        fields = {name: getattr(context, name) for name in (
            'visit_id', 'prediction_run_id', 'feature_snapshot_id', 'feature_schema_version',
            'feature_cutoff_at', 'gestational_age_days', 'gestational_age_weeks',
            'completeness', 'explanation_limitations')}
        return cls(**fields, selected_outcome=outcome, predictions=(p,),
            feature_values=tuple(f for f in context.feature_values if f.name in names),
            observation_provenance=tuple(row for row in context.observation_provenance if row.feature_name in names))
