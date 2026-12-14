"""
Practical 10 - FastAPI model-serving application.
Practical 14 - Structured prediction-event logging added (below).

Purpose:
    Expose the already-trained Practical 09 model package over HTTP so any
    client can request a one-hour-ahead PM2.5 prediction without knowing
    how the model works internally.

Roles: FastAPI defines endpoints, Uvicorn serves them, Pydantic validates
JSON, Joblib loads the saved bundle once at startup (never retrained).

Run locally (project root, .venv active):
    python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
In Docker/Render the Dockerfile CMD does the equivalent on $PORT.

Practical 14 monitoring behaviour:
    Every successful /predict appends ONE JSON Lines event (event_id,
    timestamp, features, prediction, inference latency) to
    monitoring/prediction_events.jsonl AND writes it to the app log.
    monitor_model.py later joins these events to delayed actual labels
    by event_id to measure drift and MAE/RMSE. A logging failure must
    never break a valid prediction, so file writes are wrapped in
    try/except OSError. On Render's free (ephemeral) filesystem the file
    is not durable - the log stream/container copy is for the classroom
    exercise; production would use an external event store.
"""

from pathlib import Path
import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# --------------------------------------------------------------------------
# 1. Locate the project and the saved model files.
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "pm25_model.joblib"
METADATA_PATH = ROOT / "models" / "metadata.json"
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Model package not found. Complete Practical 09 first."
    )
if not METADATA_PATH.exists():
    raise FileNotFoundError(
        "Model metadata not found. Complete Practical 09 first."
    )

# --------------------------------------------------------------------------
# 2. Load the trained model package ONCE when the API starts.
# --------------------------------------------------------------------------
bundle = joblib.load(MODEL_PATH)
pipeline = bundle["pipeline"]
feature_columns = bundle["feature_columns"]  # names AND training order
target_column = bundle["target_column"]
metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

# --------------------------------------------------------------------------
# Practical 14: prediction-event log configuration.
#   LOG_DIR/monitoring is created if missing; PREDICTION_LOG_PATH env var
#   can override the file location (e.g. a mounted volume in production).
# --------------------------------------------------------------------------
LOG_DIR = ROOT / "monitoring"
LOG_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_LOG_PATH = Path(
    os.getenv(
        "PREDICTION_LOG_PATH",
        str(LOG_DIR / "prediction_events.jsonl")
    )
)
PREDICTION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO)


def log_prediction_event(event_id, features, prediction, latency_ms):
    """Append one structured event as a JSON line; never fail the request.

    Keys follow the Practical 14 manual exactly (event_id, timestamp_utc,
    station, target_column, features, prediction,
    model_inference_latency_ms) plus a predicted_* alias for readability.
    """
    event = {
        # Client-supplied ID (batch sender) or a generated UUID (manual calls).
        "event_id": event_id or str(uuid.uuid4()),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "station": metadata.get("station", "Aotizhongxin"),
        "target_column": target_column,
        "features": features,  # exact inputs sent to the model, schema order
        "prediction": prediction,
        "predicted_pm25_next_hour": prediction,  # alias matching API response
        "model_name": metadata.get("model_name", "Ridge"),
        "forecast_horizon": "1 hour",
        # Inference-only latency (excludes network/validation time).
        "model_inference_latency_ms": latency_ms,
    }
    # allow_nan=False: reject non-standard JSON NaN/Infinity values.
    event_text = json.dumps(event, allow_nan=False)
    try:
        # Append mode: each event is one new line, file is never rewritten.
        with PREDICTION_LOG_PATH.open("a", encoding="utf-8") as log_file:
            log_file.write(event_text + "\n")
        logging.info("PREDICTION_EVENT %s", event_text)
    except OSError:
        # Logging failure should not prevent a valid prediction response.
        logging.exception("Could not write prediction event")
    return event["event_id"]


# --------------------------------------------------------------------------
# 3. Request model: optional client event_id (Practical 14) so the batch
#    sender's IDs (monitor-00001, ...) can be joined to delayed labels.
#    Old requests containing only "features" still validate.
# --------------------------------------------------------------------------
class PredictionRequest(BaseModel):
    event_id: str | None = None
    features: dict[str, float | None]  # null allowed: Pipeline imputes it


# --------------------------------------------------------------------------
# 4. Response model: same successful shape as Practical 10, plus the
#    event_id Practical 14 uses to correlate response <-> logged event.
# --------------------------------------------------------------------------
class PredictionResponse(BaseModel):
    predicted_pm25_next_hour: float
    target_column: str
    model_name: str
    station: str
    forecast_horizon: str
    event_id: str | None = None


# --------------------------------------------------------------------------
# 5. Create the FastAPI application (auto /docs page comes free).
# --------------------------------------------------------------------------
app = FastAPI(
    title="Beijing PM2.5 Prediction API",
    description=(
        "Predict PM2.5 one hour ahead using the "
        "Aotizhongxin model package."
    ),
    version="1.0.0"
)


# --------------------------------------------------------------------------
# 6. Home endpoint: GET / - "is the service up?"
# --------------------------------------------------------------------------
@app.get("/")
def home():
    return {
        # Practical 12 §12 deliberate change (second CI run trigger):
        # message updated from "...Prediction API is running".
        "message": "Beijing PM2.5 API is ready",
        "documentation": "/docs"
    }


# --------------------------------------------------------------------------
# 7. Health endpoint: GET /health - Docker/Render/uptime probes use this
#    to confirm the process is alive AND the model package loaded.
# --------------------------------------------------------------------------
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": pipeline is not None,
        "station": metadata.get("station", "Aotizhongxin"),
        "target": target_column,
        "number_of_features": len(feature_columns)
    }


# --------------------------------------------------------------------------
# 8. Prediction endpoint: POST /predict
#    Flow: Pydantic type-check -> strict feature-name check (422) ->
#    order features as trained -> measure latency -> predict (no fit)
#    -> log structured event (Practical 14) -> return JSON response.
# --------------------------------------------------------------------------
@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    received_features = request.features

    # Strict schema check: missing OR unexpected names -> 422, because a
    # typo'd feature name must never silently become a wrong prediction.
    missing_features = [
        col for col in feature_columns
        if col not in received_features
    ]
    unexpected_features = [
        col for col in received_features
        if col not in feature_columns
    ]
    if missing_features or unexpected_features:
        raise HTTPException(
            status_code=422,
            detail={
                "missing_features": missing_features,
                "unexpected_features": unexpected_features
            }
        )

    # Arrange the values in exactly the training feature order.
    input_row = {
        col: received_features[col]
        for col in feature_columns
    }
    input_df = pd.DataFrame([input_row], columns=feature_columns)

    # Time ONLY the model call (perf_counter = high-resolution clock).
    start_time = time.perf_counter()
    prediction = float(pipeline.predict(input_df)[0])
    latency_ms = (time.perf_counter() - start_time) * 1000

    # Practical 14: record this prediction as a monitoring event.
    event_id = log_prediction_event(
        request.event_id, input_row, prediction, latency_ms
    )

    return PredictionResponse(
        predicted_pm25_next_hour=prediction,
        target_column=target_column,
        model_name=metadata.get("model_name", "Ridge"),
        station=metadata.get("station", "Aotizhongxin"),
        forecast_horizon="1 hour",
        event_id=event_id
    )
