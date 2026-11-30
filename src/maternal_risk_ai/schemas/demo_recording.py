"""Only a completed released synthetic response may become a local recording."""
from typing import Literal
from uuid import UUID
from pydantic import AwareDatetime, Field
from maternal_risk_ai.schemas.prediction import FrozenRecord
from maternal_risk_ai.schemas.provider import DashboardSelection
from maternal_risk_ai.schemas.live_execution import LiveExecutionResult


class DemoRecording(FrozenRecord):
    schema_version: Literal[1] = 1
    run_id: UUID
    recorded_at: AwareDatetime
    label: Literal['Recorded live OpenAI demonstration'] = 'Recorded live OpenAI demonstration'
    selection: DashboardSelection
    source_fingerprint: str = Field(pattern=r'^[0-9a-f]{64}$')
    prediction_model_version: str
    source_policy_version: str | None
    release_policy_version: Literal['release-v1'] = 'release-v1'
    result: LiveExecutionResult
