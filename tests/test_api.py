"""API endpoint, static asset, and input validation tests using FastAPI TestClient."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api import app


def test_health_endpoint() -> None:
    """Verify GET /api/health responds with ok status and loaded models."""
    with TestClient(app) as client:
        response = client.get("/api/health")
        legacy_response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "models_loaded": True}
    assert legacy_response.status_code == 200
    assert legacy_response.json() == {"status": "ok", "models_loaded": True}


def test_public_static_and_models_endpoints() -> None:
    """Verify public/ HTML, CSS, JS, SVG, figure images, and /api/models are served."""
    with TestClient(app) as client:
        index_res = client.get("/")
        css_res = client.get("/style.css")
        js_res = client.get("/script.js")
        svg_res = client.get("/assets/heart-note.svg")
        roc_res = client.get("/figures/roc_curves.png")
        models_res = client.get("/api/models")

    assert index_res.status_code == 200
    assert "Heart Disease Risk Classification" in index_res.text
    assert css_res.status_code == 200
    assert js_res.status_code == 200
    assert svg_res.status_code == 200
    assert roc_res.status_code == 200
    assert models_res.status_code == 200

    models_data = models_res.json()
    assert "best_model" in models_data
    assert len(models_data["models"]) == 5


def test_predict_endpoint_sample_patient() -> None:
    """Verify POST /api/predict evaluates the sample patient accurately across all 5 models."""
    with TestClient(app) as client:
        response = client.post(
            "/api/predict",
            json={"age": 54, "chol": 240, "trestbps": 130, "cp": 3},
        )
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_class"] in ("No Heart Disease", "Heart Disease")
    assert 0.0 <= data["probability"] <= 1.0
    assert len(data["model_votes"]) == 5
    assert data["agreement"]["total_models"] == 5


@pytest.mark.parametrize(
    ("payload", "expected_snippet"),
    [
        ({"age": 0, "chol": 240, "trestbps": 130, "cp": 3}, "age"),
        ({"age": 140, "chol": 240, "trestbps": 130, "cp": 3}, "age"),
        ({"age": 54, "chol": 0, "trestbps": 130, "cp": 3}, "cholesterol"),
        ({"age": 54, "chol": 1200, "trestbps": 130, "cp": 3}, "cholesterol"),
        ({"age": 54, "chol": 240, "trestbps": -10, "cp": 3}, "blood pressure"),
        ({"age": 54, "chol": 240, "trestbps": 350, "cp": 3}, "blood pressure"),
        ({"age": 54, "chol": 240, "trestbps": 130, "cp": 5}, "chest pain"),
        ({"age": True, "chol": 240, "trestbps": 130, "cp": 3}, "age"),
        ({"age": 54, "chol": 240, "trestbps": 130}, "missing"),
    ],
)
def test_predict_endpoint_friendly_validation_errors(
    payload: dict[str, object],
    expected_snippet: str,
) -> None:
    """Verify out-of-range and malformed inputs return HTTP 422 with friendly JSON text."""
    with TestClient(app) as client:
        response = client.post("/api/predict", json=payload)

    assert response.status_code == 422
    body = response.json()
    assert isinstance(body["detail"], str)
    assert expected_snippet in body["detail"].lower()
    assert isinstance(body["errors"], list)
    assert len(body["errors"]) >= 1
