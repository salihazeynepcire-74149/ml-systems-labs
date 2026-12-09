from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from models import TeacherCNN
from monitoring import image_metadata, log_requests

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "checkpoints" / "baseline_fp32.pt"

CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

torch.set_num_threads(4)


def load_model():
    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model = TeacherCNN()

    if "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    model.load_state_dict(checkpoint, strict=True)
    model.eval()

    return model


@asynccontextmanager
async def lifespan(app):
    app.state.model = load_model()
    yield


app = FastAPI(
    title="Fashion-MNIST Classification API",
    description="Lab 10 - Saliha Zeynep Cire (74149)",
    version="1.0.0",
    lifespan=lifespan
)


class PredictionRequest(BaseModel):
    image: list[list[float]]


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    return JSONResponse(
        status_code=400,
        content={"detail": "Invalid input format"}
    )


def preprocess_image(image):
    try:
        array = np.asarray(image, dtype=np.float32)
    except (ValueError, TypeError):
        raise HTTPException(400, "Invalid image data")

    if array.shape != (28, 28):
        raise HTTPException(400, "Image must be 28x28")

    if not np.isfinite(array).all():
        raise HTTPException(400, "Image contains invalid values")

    if array.min() < -1 or array.max() > 1:
        raise HTTPException(400, "Values must be between -1 and 1")

    return torch.from_numpy(array).reshape(1, 1, 28, 28)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": hasattr(app.state, "model"),
        "model": "TeacherCNN",
        "device": "CPU",
        "precision": "FP32",
        "number_of_classes": 10,
        "student_id": 74149
    }


@app.post("/predict")
def predict(payload: PredictionRequest, request: Request):
    tensor = preprocess_image(payload.image)

    metadata = image_metadata(tensor)
    request.state.input_hash = metadata["input_hash"]
    request.state.input_mean = metadata["input_mean"]

    start = perf_counter()

    with torch.inference_mode():
        logits = app.state.model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    latency_ms = (perf_counter() - start) * 1000

    predicted_class = int(probabilities.argmax().item())

    request.state.prediction = predicted_class
    request.state.confidence = float(probabilities[predicted_class])

    return {
        "predicted_class": predicted_class,
        "class_name": CLASSES[predicted_class],
        "confidence": float(probabilities[predicted_class]),
        "probabilities": probabilities.tolist(),
        "latency_ms": latency_ms
    }


app.middleware("http")(log_requests)
