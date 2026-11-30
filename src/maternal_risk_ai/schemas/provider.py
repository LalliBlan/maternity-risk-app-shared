"""Read-only browsing and dashboard selection contracts; no clinical decisions."""
from decimal import Decimal
from typing import Literal

from pydantic import AwareDatetime

from maternal_risk_ai.schemas.orchestration import Workflow
from maternal_risk_ai.schemas.prediction import FrozenRecord, Identifier, Outcome


class PredictionRunOption(FrozenRecord):
    prediction_run_id: Identifier
    prediction_timestamp: AwareDatetime
    model_version: Identifier


class VisitOption(FrozenRecord):
    pregnancy_id: Identifier
    visit_id: Identifier
    visit_started_at: AwareDatetime
    gestational_age_weeks: Decimal
    runs: tuple[PredictionRunOption, ...]


class DashboardSelection(FrozenRecord):
    pregnancy_id: Identifier
    visit_id: Identifier
    prediction_run_id: Identifier
    selected_outcome: Outcome
    workflow: Workflow = 'combined'
    execution_mode: Literal['offline', 'live', 'replay'] = 'offline'
    nutrition_policy: Literal['strict', 'demo'] = 'strict'
    review_policy: Literal['full_clinical_review', 'source_only_demo'] = 'full_clinical_review'

