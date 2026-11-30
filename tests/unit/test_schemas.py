"""Validation tests use fabricated values, never clinical predictions."""
import json
from datetime import datetime, timezone
from pathlib import Path
import pytest
from pydantic import ValidationError
from maternal_risk_ai.schemas.patient import Patient
from maternal_risk_ai.schemas.pregnancy import Pregnancy
from maternal_risk_ai.schemas.visit import PrenatalVisit
from maternal_risk_ai.schemas.prediction import (
    RiskCategory, RiskPrediction, SHAPFeatureContribution, ContributionDirection,
)

EXAMPLE = Path(__file__).resolve().parents[2] / "data/synthetic/example_patient.json"


def prediction(**overrides):
    data = dict(prediction_id="test-001", visit_id="synthetic-visit-001",
                predicted_probability=0.2, risk_category="LOW",
                model_version="test-only", prediction_timestamp=datetime.now(timezone.utc))
    return RiskPrediction(**(data | overrides))


@pytest.mark.parametrize("probability", [-0.01, 1.01, float("nan"), float("inf")])
def test_invalid_probability(probability):
    with pytest.raises(ValidationError):
        prediction(predicted_probability=probability)


@pytest.mark.parametrize("probability", [0, 0.2, 1])
def test_valid_prediction(probability):
    result = prediction(predicted_probability=probability)
    assert result.predicted_probability == probability
    assert result.risk_category is RiskCategory.LOW


@pytest.mark.parametrize("category", list(RiskCategory))
def test_risk_category_enum(category):
    assert prediction(risk_category=category.value).risk_category is category
    assert prediction(risk_category=category).model_dump(mode="json")["risk_category"] == category.value


def test_invalid_category():
    with pytest.raises(ValidationError):
        prediction(risk_category="CRITICAL")


def test_negative_gestational_age():
    data = json.loads(EXAMPLE.read_text())["visit"]
    with pytest.raises(ValidationError):
        PrenatalVisit(**(data | {"gestational_age_weeks": -1}))


def test_synthetic_example_loads_and_links():
    data = json.loads(EXAMPLE.read_text())
    patient = Patient(**data["patient"])
    pregnancy = Pregnancy(**data["pregnancy"])
    visit = PrenatalVisit(**data["visit"])
    assert patient.synthetic is True
    assert pregnancy.patient_id == patient.patient_id
    assert visit.pregnancy_id == pregnancy.pregnancy_id
    assert visit.gestational_age_weeks == 20


def test_non_synthetic_patient_rejected():
    with pytest.raises(ValidationError):
        Patient(patient_id="test", age=32, synthetic=False)


@pytest.mark.parametrize("value,direction", [
    (0.1, ContributionDirection.INCREASES_RISK),
    (-0.1, ContributionDirection.DECREASES_RISK),
    (0.0, ContributionDirection.NEUTRAL),
])
def test_shap_direction(value, direction):
    contribution = SHAPFeatureContribution(feature_name="bmi", feature_value=31.2,
                                           shap_value=value, direction=direction)
    assert contribution.direction is direction


def test_inconsistent_shap_direction_rejected():
    with pytest.raises(ValidationError):
        SHAPFeatureContribution(feature_name="bmi", feature_value=31.2,
                                shap_value=-0.1, direction="INCREASES_RISK")


def test_prediction_is_immutable():
    result = prediction()
    with pytest.raises(ValidationError):
        result.predicted_probability = 0.9


def test_prediction_requires_timezone():
    with pytest.raises(ValidationError):
        prediction(prediction_timestamp=datetime(2026, 9, 28))
