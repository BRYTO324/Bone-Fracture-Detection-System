from datetime import datetime
from pydantic import BaseModel


class PredictionResponse(BaseModel):
    id: int
    case_id: int
    model_version: str
    predicted_label: str
    confidence: str
    output_path: str | None = None
    explanation_path: str | None = None
    gradcam_path: str | None = None
    created_at: datetime

    class Config:
        orm_mode = True
