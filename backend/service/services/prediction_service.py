from pathlib import Path
from typing import Any

from service.config import settings
from service.models.predictor import FracturePredictor


class FracturePredictionService:
    def __init__(self, model_path: str | None = None):
        self.predictor = FracturePredictor(model_path=model_path or settings.model_path)

    def predict(self, image_path: str) -> dict[str, Any]:
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image not found at {image_path}")
        with open(image_path, "rb") as image_file:
            image_bytes = image_file.read()
        return self.predictor.predict(image_bytes)
