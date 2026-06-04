from datetime import datetime
from pydantic import BaseModel


class CaseCreate(BaseModel):
    patient_id: int
    original_filename: str


class CaseResponse(BaseModel):
    id: int
    patient_id: int
    original_filename: str
    stored_path: str
    status: str
    predicted_label: str | None = None
    severity_score: int | None = None
    notes: str | None = None
    uploaded_at: datetime

    class Config:
        orm_mode = True
