import os
import uuid
import cv2
import numpy as np

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from pydantic import BaseModel
from typing import Optional, Literal

from backend.prediction import (
    predict_image,
    predict_with_secondary_models
)

from backend.database import (
    save_prediction,
    save_feedback,
    save_model_predictions,
    get_prediction_image_path
)

from backend.storage import (
    upload_file,
    download_file,
    delete_file
)


MAX_UPLOAD_SIZE = 10 * 1024 * 1024  # 10 MB

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FRONTEND_DIR = os.path.abspath(
    os.path.join(BASE_DIR, "..", "frontend")
)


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
    "/frontend",
    StaticFiles(directory=FRONTEND_DIR),
    name="frontend"
)


@app.get("/")
def home():
    return FileResponse(
        os.path.join(FRONTEND_DIR, "index.html")
    )


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    allowed_types = ["image/jpeg", "image/png"]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG and PNG images are supported."
        )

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
            detail="Unable to decode image."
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

    # Supabase object paths
    image_path = f"uploads/{prediction_id}{extension}"
    gradcam_path = f"gradcam/{prediction_id}_gradcam.png"

    # Prepare Grad-CAM image
    overlay = result["gradcam"]["overlay"]

    overlay_bgr = cv2.cvtColor(
        overlay,
        cv2.COLOR_RGB2BGR
    )

    success, encoded_overlay = cv2.imencode(
        ".png",
        overlay_bgr
    )

    if not success:
        raise HTTPException(
            status_code=500,
            detail="Unable to encode Grad-CAM image."
        )

    gradcam_bytes = encoded_overlay.tobytes()

    try:
        # Upload original X-ray
        upload_file(
            image_path,
            image_bytes,
            file.content_type
        )

        # Upload Grad-CAM image
        upload_file(
            gradcam_path,
            gradcam_bytes,
            "image/png"
        )

        # Save prediction and Supabase paths in MySQL
        save_prediction(
            prediction_id=prediction_id,
            image_path=image_path,
            gradcam_path=gradcam_path,
            predicted_class=result["predicted_class"],
            confidence=result["confidence"],
            pneumonia_probability=result["pneumonia_probability"]
        )

    except Exception as error:

        # Clean up partially uploaded files
        for path in [image_path, gradcam_path]:
            try:
                delete_file(path)
            except Exception:
                pass

        raise HTTPException(
            status_code=500,
            detail=f"Unable to save prediction: {str(error)}"
        )

    return {
        "prediction_id": prediction_id,
        "predicted_class": result["predicted_class"],
        "confidence": result["confidence"],
        "pneumonia_probability": result["pneumonia_probability"],
        "image_url": f"/images/{prediction_id}",
        "gradcam_url": f"/gradcam/{prediction_id}"
    }


@app.get("/images/{prediction_id}")
def get_original_image(prediction_id: str):

    prediction_record = get_prediction_image_path(prediction_id)

    if not prediction_record:
        raise HTTPException(
            status_code=404,
            detail="Prediction ID not found."
        )

    image_path = prediction_record["image_path"]

    try:
        image_bytes = download_file(image_path)

    except Exception:
        raise HTTPException(
            status_code=404,
            detail="Original image not found in storage."
        )

    media_type = (
        "image/png"
        if image_path.lower().endswith(".png")
        else "image/jpeg"
    )

    return Response(
        content=image_bytes,
        media_type=media_type
    )


@app.get("/gradcam/{prediction_id}")
def get_gradcam_image(prediction_id: str):

    prediction_record = get_prediction_image_path(prediction_id)

    if not prediction_record:
        raise HTTPException(
            status_code=404,
            detail="Prediction ID not found."
        )

    gradcam_path = prediction_record["gradcam_path"]

    try:
        image_bytes = download_file(gradcam_path)

    except Exception:
        raise HTTPException(
            status_code=404,
            detail="Grad-CAM image not found in storage."
        )

    return Response(
        content=image_bytes,
        media_type="image/png"
    )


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

    # Retrieve original X-ray from Supabase
    image_path = prediction_record["image_path"]

    try:
        image_bytes = download_file(image_path)

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve original image from storage."
        )

    # Run secondary models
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