"""Minimal patient record for synthetic development data."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class Patient(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_id: str = Field(min_length=1)
    age: int = Field(ge=0, description="Age in years at the example visit")
    synthetic: Literal[True] = True
