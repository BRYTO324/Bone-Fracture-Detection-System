from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from service.api.schemas.prediction import PredictionResponse
from service.db.models import Case, Prediction
from service.db.session import get_db
from service.services.prediction_service import FracturePredictionService

router = APIRouter()

predictor = FracturePredictionService()


@router.post("/{case_id}", response_model=PredictionResponse)
def predict_case(case_id: int, db: Session = Depends(get_db)):
    case = db.query(Case).filter(Case.id == case_id).first()
    if not case:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")

    if case.status == "completed":
        prediction = db.query(Prediction).filter(Prediction.case_id == case.id).order_by(Prediction.created_at.desc()).first()
        if prediction:
            return prediction

    result = predictor.predict(case.stored_path)
    prediction = Prediction(
        case_id=case.id,
        model_version=result.get("model_version", "v0.1"),
        predicted_label=result.get("prediction", "unknown"),
        confidence=str(result.get("confidence", 0.0)),
        output_path=result.get("output_path"),
        explanation_path=result.get("explanation_path"),
        gradcam_path=result.get("gradcam_path"),
    )

    case.predicted_label = prediction.predicted_label
    case.status = "completed"
    db.add(prediction)
    db.add(case)
    db.commit()
    db.refresh(prediction)
    return prediction
