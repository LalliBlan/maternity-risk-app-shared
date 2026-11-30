"""Visit measurements with explicit units; bounds are structural, not clinical rules."""
from datetime import date
from pydantic import BaseModel, ConfigDict, Field


class PrenatalVisit(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    visit_id: str = Field(min_length=1)
    pregnancy_id: str = Field(min_length=1)
    visit_date: date
    gestational_age_weeks: float = Field(ge=0)
    weight_kg: float = Field(gt=0)
    bmi: float = Field(gt=0, description="BMI in kg/m²")
    systolic_blood_pressure: float = Field(gt=0, description="mmHg")
    diastolic_blood_pressure: float = Field(gt=0, description="mmHg")
