from io import BytesIO

import pytest
from PIL import Image
from fastapi.testclient import TestClient

from heritage_api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True
    assert response.json()["student_id"] == 74149


def test_classes(client):
    response = client.get("/classes")
    assert response.status_code == 200
    classes = response.json()["classes"]
    assert len(classes) == 20
    assert len(set(classes)) == 20


def test_model_info(client):
    response = client.get("/model-info")
    assert response.status_code == 200

    result = response.json()

    assert result["architecture"] == "MobileNetV3-Small"
    assert result["parameters"] == 1538356
    assert result["number_of_classes"] == 20
    assert result["precision"] == "FP32"


def test_homepage(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "MIRAS AI" in response.text


def test_valid_image(client):
    buffer = BytesIO()

    Image.new("RGB", (256, 256), "white").save(
        buffer, format="PNG"
    )

    response = client.post(
        "/predict",
        files={
            "file": (
                "test.png",
                buffer.getvalue(),
                "image/png"
            )
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert 0 <= result["predicted_class"] < 20
    assert len(result["probabilities"]) == 20
    assert len(result["top3"]) == 3
    assert sum(result["probabilities"]) == pytest.approx(1.0, abs=1e-5)
    assert 0 <= result["confidence"] <= 1
    assert result["confidence"] == max(result["probabilities"])
    assert result["latency_ms"] >= 0
    assert result["total_processing_ms"] >= result["latency_ms"]

    scores = [item["confidence"] for item in result["top3"]]
    assert scores == sorted(scores, reverse=True)


def test_invalid_image(client):
    response = client.post(
        "/predict",
        files={"file": ("invalid.txt", b"invalid image", "text/plain")}
    )

    assert response.status_code == 400


def test_empty_image(client):
    response = client.post(
        "/predict",
        files={"file": ("empty.png", b"", "image/png")}
    )

    assert response.status_code == 400


def test_missing_image(client):
    response = client.post("/predict")
    assert response.status_code == 422


def test_oversized_image(client):
    response = client.post(
        "/predict",
        files={
            "file": (
                "large.png",
                b"0" * (10 * 1024 * 1024 + 1),
                "image/png"
            )
        }
    )

    assert response.status_code == 413
