"""Guardrails also revalidate copied/constructed Pydantic objects."""
from decimal import Decimal

import pytest

from maternal_risk_ai.data_access.repository import InvalidDataError
from maternal_risk_ai.guardrails.prediction_integrity import (
    assert_prediction_unchanged, validate_masking, validate_prediction,
)


def original(repository, source_tables):
    return repository.get_explanation_context(source_tables["predictions"][0]["visit_id"]).predictions[0]


@pytest.mark.parametrize("change", [
    {"predicted_probability": Decimal("0.999")}, {"risk_category": "High"},
    {"model_version": "changed"}, {"threshold_config_version": "changed"},
    {"calibration_version": "changed"}, {"explanation_source": "changed"},
])
def test_changed_evidence_rejected(repository, source_tables, change):
    prediction = original(repository, source_tables)
    with pytest.raises(InvalidDataError):
        assert_prediction_unchanged(prediction, prediction.model_copy(update=change))


def test_original_prediction_accepted(repository, source_tables):
    prediction = original(repository, source_tables)
    assert_prediction_unchanged(prediction, validate_prediction(prediction))


@pytest.mark.parametrize("change", [
    {"predicted_probability": Decimal("2")},
    {"prediction_status": "already_diagnosed"},
    {"predicted_probability": None},
    {"top_5_shap": ()},
])
def test_model_copy_cannot_bypass_boundary_validation(repository, source_tables, change):
    with pytest.raises(InvalidDataError):
        validate_prediction(original(repository, source_tables).model_copy(update=change))


@pytest.mark.parametrize("field", ["predicted_probability", "risk_category", "top_5_shap"])
def test_masked_output_rejects_scores_and_drivers(repository, source_tables, field):
    row = next(r for r in source_tables["predictions"] if r["prediction_status"] == "already_diagnosed")
    masked = next(p for p in repository.get_explanation_context(row["visit_id"]).predictions if p.prediction_id == row["prediction_id"])
    scored = original(repository, source_tables)
    with pytest.raises(InvalidDataError):
        validate_prediction(masked.model_copy(update={field: getattr(scored, field)}))


def test_diagnosis_flag_disagreement_rejected(repository, source_tables):
    prediction = original(repository, source_tables)
    with pytest.raises(InvalidDataError, match="masking"):
        validate_masking(prediction, {"pregestational_diabetes": False, "gdm_known": True})
