# Miras AI

## Turkish Cultural Heritage Recognition System

**Student:** Saliha Zeynep Cire

**Student ID:** 74149

## Project Overview

Miras AI is an image classification web application
that identifies 20 historical landmarks in Türkiye.

The application combines a trained deep learning
model, FastAPI and an interactive web interface.

## Model Information

| Property | Value |
|----------|-------|
| Architecture | MobileNetV3-Small |
| Dataset | TTY-20 |
| Precision | FP32 |
| Parameters | 1,538,356 |
| Input | 224 x 224 RGB |
| Classes | 20 |
| Model size | 6.28 MB |
| Test samples | 706 |
| Test accuracy | 89.38% |
| Top-3 accuracy | 97.03% |
| Macro F1 | 89.22% |

## Features

- JPEG and PNG image upload
- Image preview
- Top-3 landmark predictions
- Confidence visualization
- Inference latency measurement
- Model information
- Interactive API documentation
- File validation

Maximum image size: 10 MB.
Maximum image dimensions: 25 million pixels.

## Running the Application

From the lab10/individual_project directory:

    python -m uvicorn heritage_api:app --host 127.0.0.1 --port 8001

Open http://127.0.0.1:8001/ in a web browser.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | / | Web interface |
| GET | /health | Health check |
| GET | /classes | Supported landmarks |
| GET | /model-info | Model metadata |
| POST | /predict | Image prediction |
| GET | /docs | Swagger documentation |

## Testing

    python -m pytest tests/ -v

Local result: 9 passed, 0 failed.

## Manual Demonstration

| Landmark | Confidence | Inference ms |
|----------|-----------:|-------------:|
| Galata Tower | 100.00% | 83.89 |
| Anitkabir | 100.00% | 50.22 |
| Hagia Sophia | 100.00% | 68.05 |
| Pamukkale | 99.95% | 62.81 |
| Cappadocia | 100.00% | 67.34 |

All five demonstration images were correctly classified.

Average inference latency: 66.46 ms.
Average total processing latency: 133.22 ms.

Confidence values are rounded to two decimal places.

## Limitations

The model is limited to 20 known classes.
It may incorrectly classify unsupported landmarks.
High confidence does not guarantee correctness.

The demonstration images were manually selected.
Their independence from the training dataset has
not been verified.

This application is a local deployment prototype.

## Future Work

- Additional cultural heritage categories
- Unknown landmark rejection
- Model quantization
- Mobile application integration
- Public deployment

## Application Screenshots

![Miras AI Homepage](screenshots/05_homepage.png)

![Galata Tower Prediction](screenshots/06_galata_tower.png)

![Anitkabir Prediction](screenshots/07_anitkabir.png)

![Pamukkale Prediction](screenshots/08_pamukkale.png)

![Cappadocia Prediction](screenshots/09_cappadocia.png)

![Hagia Sophia Prediction](screenshots/10_hagia_sophia.png)

[All screenshots](screenshots/README.md)
