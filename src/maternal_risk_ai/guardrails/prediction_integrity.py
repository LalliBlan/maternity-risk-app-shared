"""Validate supplied outputs and their grounding; never perform inference."""
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from maternal_risk_ai.data_access.repository import InvalidDataError
from maternal_risk_ai.guardrails.data_validation import require
from maternal_risk_ai.schemas.prediction import OutcomePrediction


def validate_prediction(prediction: OutcomePrediction | Mapping[str, Any]) -> OutcomePrediction:
    """Revalidate even model_copy/model_construct results at a trust boundary."""
    data = prediction.model_dump() if isinstance(prediction, OutcomePrediction) else dict(prediction)
    try:
        return OutcomePrediction.model_validate(data)
    except (ValidationError, ValueError, TypeError):
        raise InvalidDataError("Malformed prediction or contribution contract") from None


def assert_prediction_unchanged(original: OutcomePrediction, candidate: OutcomePrediction) -> None:
    """Verify numerical outputs, masking, explanations, and all version metadata."""
    original = validate_prediction(original)
    candidate = validate_prediction(candidate)
    require(original == candidate, "Prediction evidence was modified")


def validate_masking(prediction: OutcomePrediction, snapshot: Mapping[str, Any]) -> None:
    """Validate the fixture's explicit diagnosis flags, never diagnose from tests."""
    outcome = prediction.outcome_name
    if outcome == "gdm":
        require(snapshot["pregestational_diabetes"] is not None and snapshot["gdm_known"] is not None,
                "GDM eligibility cannot be verified with missing diagnosis flags")
        status = "not_applicable" if snapshot["pregestational_diabetes"] else "already_diagnosed" if snapshot["gdm_known"] else "scored"
    elif outcome == "preeclampsia":
        require(snapshot["preeclampsia_known"] is not None,
                "Preeclampsia eligibility cannot be verified with a missing diagnosis flag")
        status = "already_diagnosed" if snapshot["preeclampsia_known"] else "scored"
    else:
        status = "scored"
    require(prediction.prediction_status == status, "Prediction masking contradicts known diagnosis flags")
    reason = prediction.status_reason
    if reason is not None:
        expected = "pregestational_diabetes" if status == "not_applicable" else "already_diagnosed" if status == "already_diagnosed" else None
        require(reason == expected, "Masking reason contradicts prediction status")


def validate_shap_grounding(prediction: OutcomePrediction, snapshot: Mapping[str, Any]) -> None:
    require(all(name in snapshot for name in prediction.model_input_features),
            "Prediction refers to an unknown snapshot feature")
    for driver in prediction.top_5_shap:
        require(driver.feature_name in snapshot, "Driver refers to an unknown snapshot feature")
        require(driver.feature_value == snapshot[driver.feature_name],
                "Driver value contradicts prediction-time snapshot")
