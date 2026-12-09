import pytest
from fastapi.testclient import TestClient
from app import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def valid_image():
    return [[0.0] * 28 for _ in range(28)]


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_student_id(client):
    assert client.get("/health").json()["student_id"] == 74149


def test_valid_prediction(client):
    response = client.post(
        "/predict", json={"image": valid_image()}
    )
    assert response.status_code == 200
    assert 0 <= response.json()["predicted_class"] < 10


def test_probability_count(client):
    response = client.post(
        "/predict", json={"image": valid_image()}
    )
    assert len(response.json()["probabilities"]) == 10


def test_probability_sum(client):
    response = client.post(
        "/predict", json={"image": valid_image()}
    )
    assert abs(sum(response.json()["probabilities"]) - 1) < 1e-5


def test_confidence(client):
    response = client.post(
        "/predict", json={"image": valid_image()}
    )
    result = response.json()
    assert 0 <= result["confidence"] <= 1
    assert result["confidence"] == max(result["probabilities"])


def test_latency(client):
    response = client.post(
        "/predict", json={"image": valid_image()}
    )
    assert response.json()["latency_ms"] >= 0


def test_invalid_shape(client):
    response = client.post(
        "/predict", json={"image": [[0.0] * 10 for _ in range(10)]}
    )
    assert response.status_code == 400


def test_invalid_range(client):
    response = client.post(
        "/predict", json={"image": [[2.0] * 28 for _ in range(28)]}
    )
    assert response.status_code == 400


def test_missing_image(client):
    response = client.post("/predict", json={})
    assert response.status_code == 400
