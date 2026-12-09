"""
Pydantic Schemas for X-VitalGNN Phase N2 Production REST API.
"""

from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field, field_validator

class VitalSignRow(BaseModel):
    HR: Optional[float] = Field(None, description="Heart Rate (bpm)")
    O2Sat: Optional[float] = Field(None, description="Oxygen Saturation (%)")
    Temp: Optional[float] = Field(None, description="Body Temperature (°C)")
    SBP: Optional[float] = Field(None, description="Systolic Blood Pressure (mmHg)")
    MAP: Optional[float] = Field(None, description="Mean Arterial Pressure (mmHg)")
    DBP: Optional[float] = Field(None, description="Diastolic Blood Pressure (mmHg)")
    Resp: Optional[float] = Field(None, description="Respiration Rate (breaths/min)")

class PredictionRequest(BaseModel):
    model: Optional[str] = Field("12h", description="Model variant: '6h' or '12h'")
    patient_id: Optional[Union[int, str]] = Field(None, description="Optional patient identifier for clinical logging")
    vitals: Optional[List[VitalSignRow]] = Field(None, description="List of hourly vital sign observations")
    observations: Optional[List[VitalSignRow]] = Field(None, description="Alias for vitals")
    explain: bool = Field(True, description="Whether to compute model attribution")

    @field_validator('model')
    @classmethod
    def validate_model_name(cls, v):
        if v not in ["6h", "12h"]:
            raise ValueError("Model must be '6h' or '12h'.")
        return v

class HealthResponse(BaseModel):
    status: str = "healthy"
    model_name: str = "Temporal-Dynamics X-VitalGNN"
    decision_threshold_12h: float = 0.36
    decision_threshold_6h: float = 0.30
    device: str
    checkpoint_loaded: bool = True
