"""
Practical 12 - Automated API tests (pytest + FastAPI TestClient).

Purpose:
    CI must prove the API behaves correctly WITHOUT a human opening the
    browser each time. TestClient sends HTTP-like requests directly to
    the FastAPI app (no Uvicorn server needed) and we assert on status
    codes and JSON bodies.

    Exactly five tests, as the manual requires:
      1. GET /            -> 200 + "API is running" message
      2. GET /health      -> 200 + healthy + model_loaded is True
      3. POST /predict    -> 200 + numeric prediction + correct target
      4. POST /predict with a missing feature    -> 422
      5. POST /predict with an unexpected feature -> 422

Note: the prediction test sends 0.0 for every feature. That is a shaped
dummy input to verify plumbing, NOT a meaningful air-quality forecast.
"""

from pathlib import Path

import joblib
from fastapi.testclient import TestClient

from src.api import app

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "pm25_model.joblib"

# Read the exact input schema saved with the model (never invent names).
bundle = joblib.load(MODEL_PATH)
FEATURE_COLUMNS = bundle["feature_columns"]

# TestClient talks to the app in-process; no server/port needed.
client = TestClient(app)


def valid_payload():
    """Create a request with every required numeric feature."""
    return {
        "features": {
            name: 0.0 for name in FEATURE_COLUMNS
        }
    }


def test_home_endpoint():
    # GET / should confirm the service is running.
    response = client.get("/")
    assert response.status_code == 200
    # Updated for Practical 12 §12 deliberate home-message change.
    assert "API is ready" in response.json()["message"]


def test_health_endpoint():
    # GET /health should report healthy AND that the model loaded.
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_prediction_endpoint():
    # A correctly shaped POST /predict returns a numeric prediction
    # for the model's own target column.
    response = client.post("/predict", json=valid_payload())
    assert response.status_code == 200
    result = response.json()
    assert "predicted_pm25_next_hour" in result
    assert isinstance(result["predicted_pm25_next_hour"], (int, float))
    assert result["target_column"] == bundle["target_column"]


def test_missing_feature_is_rejected():
    # Removing one required feature must be rejected with 422.
    payload = valid_payload()
    first_feature = FEATURE_COLUMNS[0]
    del payload["features"][first_feature]
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_unexpected_feature_is_rejected():
    # An invented feature name must also be rejected with 422 -
    # silently ignoring it could hide client bugs.
    payload = valid_payload()
    payload["features"]["unexpected_feature"] = 1.0
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
