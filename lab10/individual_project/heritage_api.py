from contextlib import asynccontextmanager
from time import perf_counter
from io import BytesIO

from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image, UnidentifiedImageError

from inference import load_model, predict_image, model_info

MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000


@asynccontextmanager
async def lifespan(app):
    app.state.model, app.state.classes = load_model()
    app.state.info = model_info(
        app.state.model,
        app.state.classes
    )
    yield


app = FastAPI(
    title="Miras AI",
    description="Turkish Cultural Heritage Recognition System",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": hasattr(app.state, "model"),
        "project": "Miras AI",
        "student_id": 74149,
        "number_of_classes": len(app.state.classes)
    }


@app.get("/classes")
def classes():
    return {
        "classes": app.state.classes
    }


@app.get("/model-info")
def get_model_info():
    return app.state.info


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    start = perf_counter()

    data = file.file.read(MAX_FILE_SIZE + 1)

    if not data:
        raise HTTPException(400, "Empty file")

    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(413, "Maximum file size is 10 MB")

    try:
        with Image.open(BytesIO(data)) as original:
            if original.format not in ["JPEG", "PNG"]:
                raise HTTPException(
                    400, "Only JPEG and PNG images are supported"
                )

            if original.width * original.height > MAX_PIXELS:
                raise HTTPException(413, "Image dimensions are too large")

            image = original.convert("RGB")

    except Image.DecompressionBombError:
        raise HTTPException(413, "Image dimensions are too large")

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(400, "Invalid image file")

    result = predict_image(
        app.state.model,
        app.state.classes,
        image
    )

    result["total_processing_ms"] = (
        perf_counter() - start
    ) * 1000

    return result


from pathlib import Path
from fastapi.responses import FileResponse


@app.get("/", include_in_schema=False)
def homepage():
    return FileResponse(
        Path(__file__).resolve().parent / "static/index.html"
    )
