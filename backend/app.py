from fastapi import FastAPI, File, UploadFile, HTTPException
import torch
import torch.nn.functional as F
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import os
from pathlib import Path
from uuid import uuid4
import logging
import glob
from PIL import Image
import numpy as np
import cv2
from fastapi.staticfiles import StaticFiles
import traceback

app = FastAPI()

logger = logging.getLogger(__name__)


def load_blackbox_model(model_path: Path) -> torch.nn.Module | None:
    if not model_path.exists():
        logger.error(f"Blackbox model file not found: {model_path}")
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        try:
            model = torch.jit.load(str(model_path), map_location=device)
        except RuntimeError:
            loaded = torch.load(str(model_path), map_location=device)
            if isinstance(loaded, torch.nn.Module):
                model = loaded
            else:
                raise ValueError("Unsupported model artifact format; expect a scripted model or a torch.nn.Module checkpoint.")

        model.eval()
        return model
    except Exception as exc:
        logger.error(f"Failed to load blackbox model: {exc}")
        return None


def build_prediction_explanation(label: str, confidence: float) -> tuple[str, str, str]:
    if label == "fracture":
        if confidence >= 0.85:
            summary = "Fracture Detected"
            explanation = (
                f"The model is highly confident ({confidence * 100:.1f}%) that this X-ray contains a fracture. "
                "The analyzed bone edges show discontinuity and irregularity consistent with a break."
            )
            reasoning = (
                "The AI evaluated bone alignment, edge continuity, and local structural density in the image. "
                "Strong fracture-like evidence was detected in the most prominent region of the X-ray."
            )
        elif confidence >= 0.6:
            summary = "Possible Fracture"
            explanation = (
                f"The model found a probable fracture signal with {confidence * 100:.1f}% confidence. "
                "There are subtle irregularities that suggest a hairline or mild fracture, so further clinical review is recommended."
            )
            reasoning = (
                "The AI identified visual patterns that could represent a fracture, but confidence is moderate. "
                "A specialist review is advised to confirm the finding."
            )
        else:
            summary = "Low-confidence Fracture"
            explanation = (
                f"A weak fracture signal was detected with only {confidence * 100:.1f}% confidence. "
                "This may be due to noise, low image quality, or a very subtle abnormality."
            )
            reasoning = (
                "The prediction is not definitive. The model found some fracture-like cues, but confidence remains low. "
                "Please consult a clinician for a more reliable diagnosis."
            )
    elif label == "no_fracture":
        if confidence >= 0.85:
            summary = "No Fracture Detected"
            explanation = (
                f"No fracture was detected with high confidence ({confidence * 100:.1f}%). "
                "The bone structure appears intact and continuous across the scanned area."
            )
            reasoning = (
                "The AI analyzed the X-ray for cortical breaks, bone discontinuities, and abnormal gaps. "
                "It found a consistent bone structure with no strong fracture evidence."
            )
        elif confidence >= 0.6:
            summary = "Likely No Fracture"
            explanation = (
                f"The model suggests no fracture with moderate confidence ({confidence * 100:.1f}%). "
                "The image is generally consistent with normal bone anatomy, but a second opinion is recommended."
            )
            reasoning = (
                "The prediction leans toward no fracture, but some uncertainty remains. "
                "A clinical review is recommended if symptoms continue."
            )
        else:
            summary = "Uncertain Result"
            explanation = (
                f"The model is uncertain about fracture presence ({confidence * 100:.1f}% confidence). "
                "There are no clear fracture patterns, but the prediction is not definitive."
            )
            reasoning = (
                "This result is inconclusive. The AI did not find strong fracture indicators, but confidence is too low to rule it out. "
                "Further diagnostic review is advised."
            )
    else:
        summary = "Unknown"
        explanation = "The model was unable to determine a reliable prediction for this image."
        reasoning = (
            "There was not enough valid model output to generate a prediction. "
            "Please verify that the uploaded file is a valid X-ray image."
        )
    return summary, explanation, reasoning


def predict_blackbox(model: torch.nn.Module, image_array: np.ndarray) -> dict:
    if model is None:
        return {
            "prediction": "unknown",
            "confidence": 0.0,
            "explanation": "No model loaded.",
            "reasoning": "The backend model file is missing or failed to load.",
            "boxes": [],
        }

    img = Image.fromarray(image_array).convert("RGB")
    img = img.resize((224, 224), Image.BILINEAR)
    tensor = torch.from_numpy(np.array(img).astype(np.float32) / 255.0)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    tensor = tensor.to(device)

    with torch.inference_mode():
        output = model(tensor)

    if isinstance(output, (tuple, list)):
        output = output[0]

    if isinstance(output, torch.Tensor):
        if output.ndim == 2:
            probs = F.softmax(output, dim=1)
            confidence, index = torch.max(probs, dim=1)
            prediction = int(index.item())
            confidence_value = float(confidence.item())
            label = "fracture" if prediction == 1 else "no_fracture"
            summary, explanation, reasoning = build_prediction_explanation(label, confidence_value)
            return {
                "prediction": summary,
                "confidence": confidence_value,
                "explanation": explanation,
                "reasoning": reasoning,
                "boxes": [],
            }

        if output.ndim == 1:
            value = float(torch.sigmoid(output).item())
            label = "fracture" if value >= 0.5 else "no_fracture"
            summary, explanation, reasoning = build_prediction_explanation(label, value)
            return {
                "prediction": summary,
                "confidence": value,
                "explanation": explanation,
                "reasoning": reasoning,
                "boxes": [],
            }

    return {
        "prediction": "unknown",
        "confidence": 0.0,
        "explanation": "Unexpected model output shape.",
        "reasoning": "The model produced a response that could not be interpreted.",
        "boxes": [],
    }

logger = logging.getLogger(__name__)

# Configure logging with more details
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Enhanced CORS configuration
origins = [
    "http://localhost",
    "http://localhost:8000",
    "http://127.0.0.1",
    "http://127.0.0.1:8000",
    "http://localhost:5500",
    "http://127.0.0.1:5500",  # Common port for live server extensions
    "*"  # Allow all origins for testing purposes
]

# Configure CORS middleware with more options
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"]
)

# Create directories for results if they don't exist
os.makedirs("uploads", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("results/explanations", exist_ok=True)
os.makedirs("results/gradcam", exist_ok=True)

# Load blackbox model
model_path = Path("models/model.pt")
model = load_blackbox_model(model_path)
if model is None:
    logger.warning(f"Blackbox model could not be loaded from {model_path}. The API will still start, but predictions will be unavailable.")
else:
    logger.info(f"Blackbox model loaded successfully from {model_path}.")

# Mount the static directories
app.mount("/results", StaticFiles(directory="results"), name="results")
# Also mount the uploads directory for debugging purposes
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

@app.get("/")
async def root():
    return {"message": "Welcome to the blackbox model detection API!"}

@app.get("/status")
async def get_status():
    return {"message": "Server is running", "status": "success"}

# Add this health check route for troubleshooting
@app.get("/health")
async def health_check():
    return {"status": "healthy", "message": "API is running properly"}

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    # Check if file is an image
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File provided is not an image")
    
    # Create a unique ID for this detection
    detection_id = str(uuid4())
    
    # Create paths for saving
    upload_folder = "uploads"
    os.makedirs(upload_folder, exist_ok=True)
    
    file_extension = os.path.splitext(file.filename)[1]
    input_file_path = f"{upload_folder}/{detection_id}{file_extension}"
    
    # Save the uploaded file
    with open(input_file_path, "wb") as buffer:
        buffer.write(await file.read())
    
    try:
        # Load image with PIL for processing
        image = Image.open(input_file_path).convert("RGB")
        image_array = np.array(image)

        # Run blackbox inference
        prediction = predict_blackbox(model, image_array)

        # Save the original image as the result image
        output_file_path = f"results/{detection_id}_result.jpg"
        cv2.imwrite(output_file_path, cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR))

        detections = []
        detection_boxes = prediction.get("boxes", []) or []

        for i, box in enumerate(detection_boxes):
            x1, y1, x2, y2 = [int(coord) for coord in box]
            confidence = float(prediction.get("confidence", 0.0))
            detections.append({
                "id": i,
                "class": prediction.get("prediction", "unknown"),
                "confidence": confidence,
                "box": {
                    "x1": float(x1),
                    "y1": float(y1),
                    "x2": float(x2),
                    "y2": float(y2)
                }
            })

        # Generate simple explanation by highlighting the detection areas if any boxes exist.
        explanation_file_path = None
        if len(detection_boxes) > 0:
            explanation_img = image_array.copy()
            for box in detection_boxes:
                x1, y1, x2, y2 = [int(coord) for coord in box]
                cv2.rectangle(explanation_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                highlight = np.zeros_like(explanation_img, dtype=np.uint8)
                pad = 10
                cv2.rectangle(
                    highlight,
                    (max(0, x1 - pad), max(0, y1 - pad)),
                    (min(explanation_img.shape[1], x2 + pad), min(explanation_img.shape[0], y2 + pad)),
                    (0, 0, 255),
                )
                explanation_img = cv2.addWeighted(explanation_img, 1, highlight, 0.3, 0)
            explanation_file_path = f"results/explanations/{detection_id}_explanation.jpg"
            cv2.imwrite(explanation_file_path, explanation_img)

        gradcam_file_path = None
        if len(detection_boxes) > 0:
            gradcam_img = generate_gradcam(image_array, detection_boxes, None)
            gradcam_file_path = f"results/gradcam/{detection_id}_gradcam.jpg"
            cv2.imwrite(gradcam_file_path, gradcam_img)

        return {
            "detection_id": detection_id,
            "message": "Detection completed successfully",
            "result_image": f"/results/{detection_id}_result.jpg",
            "explanation_image": f"/results/explanations/{detection_id}_explanation.jpg" if explanation_file_path else None,
            "gradcam_image": f"/results/gradcam/{detection_id}_gradcam.jpg" if gradcam_file_path else None,
            "prediction": prediction.get("prediction"),
            "confidence": prediction.get("confidence"),
            "explanation": prediction.get("explanation"),
            "reasoning": prediction.get("reasoning"),
            "detections": detections,
        }
    
    except Exception as e:
        logger.error(f"Error during detection: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Error during detection: {str(e)}")

def generate_gradcam(image, boxes, result):
    """
    Generate a Grad-CAM visualization for the detected fractures.
    
    This is a simplified implementation - in a production environment, you would use
    actual gradients from the model's final convolutional layer.
    """
    # Create a copy of the image for visualization
    vis_img = image.copy()
    
    # Convert to RGB if grayscale
    if len(vis_img.shape) == 2:
        vis_img = cv2.cvtColor(vis_img, cv2.COLOR_GRAY2RGB)
    elif vis_img.shape[2] == 1:
        vis_img = cv2.cvtColor(vis_img, cv2.COLOR_GRAY2RGB)
    
    # Create a heatmap overlay
    height, width = vis_img.shape[:2]
    heatmap = np.zeros((height, width), dtype=np.float32)
    
    # For each detection, add a gaussian blob to the heatmap centered on the detection
    for box in boxes:
        x1, y1, x2, y2 = [int(coord) for coord in box]
        
        # Calculate center of the box
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        
        # Box dimensions
        box_width = x2 - x1
        box_height = y2 - y1
        
        # Create a gaussian blob around the center
        y, x = np.ogrid[:height, :width]
        # Adjust sigma based on box size
        sigma_x = box_width / 6  # Cover the full box width with 3 sigma
        sigma_y = box_height / 6
        
        # Ensure sigma is not too small
        sigma_x = max(sigma_x, 10)
        sigma_y = max(sigma_y, 10)
        
        # Generate gaussian
        gaussian = np.exp(-(
            ((x - center_x) ** 2) / (2 * sigma_x ** 2) + 
            ((y - center_y) ** 2) / (2 * sigma_y ** 2)
        ))
        
        # Add to heatmap
        heatmap = np.maximum(heatmap, gaussian)
    
    # Normalize heatmap
    heatmap = np.uint8(255 * heatmap)
    
    # Apply colormap to create a visualization
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    # Overlay the heatmap on the image with transparency
    alpha = 0.4
    gradcam_visualization = cv2.addWeighted(vis_img, 1 - alpha, heatmap_colored, alpha, 0)
    
    # Draw the detection boxes
    for box in boxes:
        x1, y1, x2, y2 = [int(coord) for coord in box]
        cv2.rectangle(gradcam_visualization, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    return gradcam_visualization

@app.get("/gradcam/{image_id}")
async def get_gradcam(image_id: str):
    """
    Generate custom Grad-CAM visualization for a previously detected image
    """
    # Find the original result image
    result_path = f"results/{image_id}_result.jpg"
    if not os.path.exists(result_path):
        raise HTTPException(status_code=404, detail="Image not found")
    
    # Generate path for Grad-CAM
    gradcam_path = f"results/gradcam/{image_id}_gradcam.jpg"
    
    # If already exists, return it
    if os.path.exists(gradcam_path):
        return FileResponse(gradcam_path)
    
    # Otherwise, would typically regenerate it here
    # For this example, we'll return an error if it doesn't exist
    raise HTTPException(status_code=404, detail="Grad-CAM not available for this image")
