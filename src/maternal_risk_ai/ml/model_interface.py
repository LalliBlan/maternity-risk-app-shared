"""Contract only: no trained model, preprocessing, or prediction implementation."""
from collections.abc import Mapping
from typing import Protocol, TypeAlias

FeatureValue: TypeAlias = float | int | str | bool | None
Features: TypeAlias = Mapping[str, FeatureValue]


class RiskModel(Protocol):
    def predict_proba(self, features: Features) -> float:
        """Return one finite probability in [0, 1] for a single visit.

        Implementations must define preprocessing, outcome, and model version.
        The future prediction service must validate output via RiskPrediction.
        """
        ...
