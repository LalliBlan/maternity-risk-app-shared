"""Minimal pregnancy record; dates are supplied rather than inferred."""
from datetime import date
from pydantic import BaseModel, ConfigDict, Field


class Pregnancy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pregnancy_id: str = Field(min_length=1)
    patient_id: str = Field(min_length=1)
    estimated_due_date: date
    pregnancy_start_date: date | None = None
