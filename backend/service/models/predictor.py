import logging
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from service.config import settings

logger = logging.getLogger(__name__)


class FracturePredictor:
    def __init__(self, model_path: str | None = None):
        self.model_path = Path(model_path or settings.model_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.load_model()

    def load_model(self) -> torch.nn.Module | None:
        if not self.model_path.exists():
            logger.warning(f"Model file not found at {self.model_path}")
            return None

        logger.info(f"Loading blackbox model from {self.model_path}")
        try:
            try:
                model = torch.jit.load(str(self.model_path), map_location=self.device)
            except RuntimeError:
                loaded = torch.load(str(self.model_path), map_location=self.device)
                if isinstance(loaded, torch.nn.Module):
                    model = loaded
                else:
                    raise ValueError("Unsupported model artifact. Use a scripted TorchScript model or a torch.nn.Module checkpoint.")

            model.eval()
            return model
        except Exception as exc:
            logger.error(f"Failed to load blackbox model: {exc}")
            return None

    def preprocess(self, image_bytes: bytes) -> torch.Tensor:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        image = image.resize(tuple(settings.model_input_size), Image.BILINEAR)
        array = np.array(image).astype(np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
        return tensor.to(self.device)

    def postprocess(self, output: torch.Tensor) -> dict[str, Any]:
        if output.ndim == 2:
            probs = F.softmax(output, dim=1)
            confidence, index = torch.max(probs, dim=1)
            index = int(index.item())
            confidence = float(confidence.item())
            label = settings.model_labels[index] if index < len(settings.model_labels) else str(index)
            return {
                "prediction": label,
                "confidence": confidence,
                "model_version": self.model_path.stem,
            }

        if output.ndim == 1:
            probability = float(torch.sigmoid(output).item())
            label = settings.model_labels[1] if probability >= 0.5 else settings.model_labels[0]
            return {
                "prediction": label,
                "confidence": probability,
                "model_version": self.model_path.stem,
            }

        return {
            "prediction": "unknown",
            "confidence": 0.0,
            "model_version": self.model_path.stem,
        }

    def predict(self, image_bytes: bytes) -> dict[str, Any]:
        if self.model is None:
            return {
                "prediction": "unknown",
                "confidence": 0.0,
                "explanation": "No model loaded.",
                "boxes": [],
                "model_version": "unavailable",
            }

        tensor = self.preprocess(image_bytes)
        with torch.inference_mode():
            output = self.model(tensor)

        if isinstance(output, (tuple, list)):
            output = output[0]

        if isinstance(output, torch.Tensor):
            metadata = self.postprocess(output)
        else:
            metadata = {
                "prediction": str(output),
                "confidence": 0.0,
                "model_version": self.model_path.stem,
            }

        metadata["explanation"] = "Blackbox model inference result."
        metadata["boxes"] = []
        return metadata
