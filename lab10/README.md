# Lab 10 - ML Model Deployment and Monitoring

## Student Information

- Name: Saliha Zeynep Cire
- Student ID: 74149
- University: Vistula University
- Course: Machine Learning
- Group: 01

## Overview

This laboratory implements an end-to-end machine
learning serving and monitoring system using a
previously trained Fashion-MNIST classification model.

## Model Artifact

- Architecture: TeacherCNN
- Precision: FP32
- Parameters: 997,434
- Device: CPU
- Classes: 10
- Baseline accuracy: 92.30%

## Input and Output Schema

The prediction endpoint accepts a JSON object with
an image field containing a 28 x 28 grayscale array.

Pixel values must be normalized to [-1, 1].
The internal tensor shape is [1, 1, 28, 28].
The internal data type is float32.

The API returns:
- Predicted class ID
- Class name
- Confidence
- Ten class probabilities
- Inference latency in milliseconds

## Installation

Python 3.11 is recommended.

Install CPU PyTorch and torchvision, followed by
the dependencies in requirements-ci.txt.

Additional experimental dependencies include
Locust, requests, scipy, pandas and matplotlib.

## Running the API

From the lab10 directory:

    python -m uvicorn app:app --host 127.0.0.1 --port 8000

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /health | Model health check |
| POST | /predict | Image classification |
| GET | /docs | Swagger documentation |

## Automated Testing

    python -m pytest tests/ -v

Local results: 16 passed, 0 failed.

The accuracy regression test evaluates 1,000
Fashion-MNIST test images using seed 42.

| Metric | Value |
|--------|-------|
| Lab 8 baseline | 92.30% |
| Minimum accuracy | 90.30% |
| Lab 10 regression accuracy | 92.90% |
| Correct predictions | 929/1000 |

The regression experiment evaluates the model directly.
Separate API tests verify the serving interface.

## Load Testing

Locust experiments were conducted with
1, 10, 50 and 100 concurrent virtual users.

The four valid experiments processed 30,969 requests
without failures.

Maximum observed throughput: 645.44 requests/second.

See results/load_testing/ for raw measurements,
summary tables and performance plots.

## Monitoring

The API records request metadata in JSONL format:

- UTC timestamp
- SHA-256 input hash
- Prediction and confidence
- Request latency
- HTTP status code
- Normalized mean pixel intensity

Raw input images are not stored in request logs.

## Drift Detection

A two-sample Kolmogorov-Smirnov test compares
incoming data with a training reference distribution.

The alert threshold is p < 0.01.

| Scenario | Accuracy | Drift status |
|----------|----------|--------------|
| Normal | 93.00% | NORMAL |
| Brightness shift | 80.50% | ALERT |

See results/monitoring/ for experimental evidence.

## Retraining and Technical Debt

- RETRAINING_POLICY.md
- TECHNICAL_DEBT.md

## Continuous Integration

The GitHub Actions workflow is located at:

    .github/workflows/lab10-ci.yml

The workflow includes model verification, automated
testing and artifact upload for both applications.

Local and remote CI testing completed successfully. The intentional failure experiment was also verified.

## Individual Project

Miras AI is a Turkish cultural heritage image
recognition application.

See individual_project/README.md for details.

## Limitations

- Deployment is local rather than publicly hosted.
- Load testing was completed before monitoring integration.
- Drift was simulated under controlled conditions.
- Retraining approval is manual.
- GitHub Actions execution verified successfully.

## Screenshot Evidence

- [API Health Check](screenshots/01_health.png)
- [Swagger Documentation](screenshots/02_swagger.png)
- [Miras AI Demonstration](individual_project/screenshots/README.md)


## CI Verification Evidence

- [CI Results Report](CI_RESULTS.md)
- [Successful CI](screenshots/03_ci_results.png)
- [Intentional Failure](screenshots/03_ci_results.png)
- [Failure Details](screenshots/04_ci_failure_details.png)

Windows verification: 25/25 automated tests passed.

