import os
import uuid
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from backend.prediction import predict_image
from backend.database import save_prediction
from pydantic import BaseModel
from typing import Optional, Literal
from backend.database import (
    save_prediction,
    save_feedback,
    save_model_predictions,
    get_prediction_image_path
)
from backend.prediction import predict_with_secondary_models
from fastapi.responses import FileResponse
MAX_UPLOAD_SIZE = 10 * 1024 * 1024  # 10 MB
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_DIR = os.path.join(BASE_DIR, "storage", "uploads")
GRADCAM_DIR = os.path.join(BASE_DIR, "storage", "gradcam")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(GRADCAM_DIR, exist_ok=True)

app = FastAPI(
    title="Pneumonia Detection API",
    description="Chest X-ray classification using deep learning.",
    version="1.0.0"
)

class FeedbackRequest(BaseModel):
    prediction_id: str
    is_correct: bool
    suggested_class: Optional[
        Literal["NORMAL", "PNEUMONIA"]
    ] = None

app.mount(
    "/static",
    StaticFiles(directory=os.path.join(BASE_DIR, "storage")),
    name="static"
)


FRONTEND_DIR = os.path.abspath(
    os.path.join(BASE_DIR, "..", "frontend")
)

app.mount(
    "/frontend",
    StaticFiles(directory=FRONTEND_DIR),
    name="frontend"
)

@app.get("/")
def home():
    return FileResponse(
        os.path.join(BASE_DIR, "..", "frontend", "index.html")
    )

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    allowed_types = ["image/jpeg", "image/png"]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG and PNG images are supported."
        )

    # Read image with size restriction
    image_bytes = await file.read(MAX_UPLOAD_SIZE + 1)

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    if len(image_bytes) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 10 MB."
        )

    # Validate actual image format
    if file.content_type == "image/jpeg":
        valid_signature = image_bytes.startswith(b"\xff\xd8\xff")
    else:
        valid_signature = image_bytes.startswith(
            b"\x89PNG\r\n\x1a\n"
        )

    if not valid_signature:
        raise HTTPException(
            status_code=400,
            detail="Invalid image format or file extension."
        )

    # Validate image decoding
    image_array = cv2.imdecode(
        np.frombuffer(image_bytes, np.uint8),
        cv2.IMREAD_COLOR
    )

    if image_array is None:
        raise HTTPException(
            status_code=400,
            detail="Unable to decode image. Please upload a valid image."
        )

    prediction_id = str(uuid.uuid4())

    try:
        result = predict_image(image_bytes)

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Unable to process image: {str(error)}"
        )

    extension = ".png" if file.content_type == "image/png" else ".jpg"

    image_filename = prediction_id + extension
    gradcam_filename = prediction_id + "_gradcam.png"

    image_path = os.path.join(UPLOAD_DIR, image_filename)
    gradcam_path = os.path.join(GRADCAM_DIR, gradcam_filename)

    with open(image_path, "wb") as image_file:
        image_file.write(image_bytes)

    overlay = result["gradcam"]["overlay"]

    overlay_bgr = cv2.cvtColor(
        overlay,
        cv2.COLOR_RGB2BGR
    )

    cv2.imwrite(gradcam_path, overlay_bgr)

    save_prediction(
        prediction_id=prediction_id,
        image_path=image_path,
        gradcam_path=gradcam_path,
        predicted_class=result["predicted_class"],
        confidence=result["confidence"],
        pneumonia_probability=result["pneumonia_probability"]
    )

    return {
        "prediction_id": prediction_id,
        "predicted_class": result["predicted_class"],
        "confidence": result["confidence"],
        "pneumonia_probability": result["pneumonia_probability"],
        "image_url": f"/static/uploads/{image_filename}",
        "gradcam_url": f"/static/gradcam/{gradcam_filename}"
    }

@app.post("/feedback")
def submit_feedback(feedback: FeedbackRequest):

    prediction_record = get_prediction_image_path(
        feedback.prediction_id
    )

    if not prediction_record:
        raise HTTPException(
            status_code=404,
            detail="Prediction ID not found."
        )

    if not feedback.is_correct and not feedback.suggested_class:
        raise HTTPException(
            status_code=400,
            detail="Please provide your suggested class."
        )

    if feedback.is_correct and feedback.suggested_class:
        raise HTTPException(
            status_code=400,
            detail="Suggested class should only be provided when prediction is incorrect."
        )

    save_feedback(
        prediction_id=feedback.prediction_id,
        is_correct=feedback.is_correct,
        suggested_class=feedback.suggested_class
    )

    if feedback.is_correct:
        return {
            "message": "Thank you for confirming the prediction.",
            "secondary_models_run": False
        }

    image_path = prediction_record["image_path"]

    with open(image_path, "rb") as image_file:
        image_bytes = image_file.read()

    secondary_results = predict_with_secondary_models(
        image_bytes
    )

    save_model_predictions(
        feedback.prediction_id,
        secondary_results
    )

    return {
        "message": "Feedback saved and secondary models evaluated.",
        "secondary_models_run": True,
        "secondary_predictions": secondary_results
    }