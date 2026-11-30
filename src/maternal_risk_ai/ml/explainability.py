"""Contract only: no SHAP calculations or model loading."""
from typing import Protocol
from maternal_risk_ai.ml.model_interface import Features
from maternal_risk_ai.schemas.prediction import SHAPFeatureContribution


class SHAPExplainer(Protocol):
    def explain(self, features: Features) -> list[SHAPFeatureContribution]:
        """Explain one visit using the same model and preprocessing as inference.

        A future implementation must document the baseline and output scale.
        """
        ...
