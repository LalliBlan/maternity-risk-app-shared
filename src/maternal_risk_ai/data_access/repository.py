"""Storage-independent explanation retrieval contract and safe public errors."""
from typing import Protocol

from maternal_risk_ai.schemas.explanation_context import ExplanationContext


class RepositoryError(ValueError):
    """Base error. Messages deliberately exclude patient values and identifiers."""


class InvalidDataError(RepositoryError):
    """Malformed, contradictory, duplicate, or incorrectly linked evidence."""


class UnknownVisitError(RepositoryError):
    """The requested visit is absent."""


class PredictionRunNotFoundError(RepositoryError):
    """The visit exists but the requested prediction run does not."""


class AmbiguousPredictionRunError(RepositoryError):
    """An explicit run identifier is required."""


class IncompleteProvenanceError(RepositoryError):
    """Strict retrieval requires all measurement provenance records."""


class ExplanationRepository(Protocol):
    def get_explanation_context(
        self, visit_id: str, prediction_run_id: str | None = None,
    ) -> ExplanationContext:
        """Return immutable evidence, or raise a RepositoryError; never predict."""
        ...
