from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from service.api.schemas.case import CaseResponse
from service.db.models import Case, User
from service.db.session import get_db
from service.utils.storage import save_upload

router = APIRouter()


@router.post("/upload", response_model=CaseResponse)
async def upload_case(
    patient_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Only image files are supported")

    patient = db.query(User).filter(User.id == patient_id, User.role == "patient").first()
    if not patient:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found")

    file_bytes = await file.read()
    stored_path = save_upload(file_bytes, file.filename)
    case = Case(
        patient_id=patient.id,
        original_filename=file.filename,
        stored_path=stored_path,
        status="uploaded",
    )
    db.add(case)
    db.commit()
    db.refresh(case)
    return case


@router.get("/{case_id}", response_model=CaseResponse)
def get_case(case_id: int, db: Session = Depends(get_db)):
    case = db.query(Case).filter(Case.id == case_id).first()
    if not case:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")
    return case
