"""
Practical 14 - Send a simulated production batch to the running API.

Purpose:
    Monitoring needs MANY observations, not one request. This script takes
    the latest 100 rows of the chronological test split (simulated incoming
    traffic - order is preserved, never shuffled) and POSTs each row's
    FEATURES to the API. The actual next-hour target is deliberately NOT
    sent: at prediction time the future is unknown. Targets are saved
    separately in monitoring/monitoring_labels.csv keyed by event_id,
    simulating the one-hour label delay of a real forecasting system.
    monitor_model.py joins predictions to these labels afterwards.

Adaptation: our Practical 04 test file is test_features.csv (manual's
test.csv), target target_pm25_next_hour.

Run the API first (local Uvicorn on 127.0.0.1:8000, or the Docker
container from the manual; with Docker you then copy the event log out
with `docker cp pm25-monitoring:/app/monitoring/prediction_events.jsonl
monitoring/prediction_events.jsonl` - locally the file is already here).
"""

from pathlib import Path
import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "pm25_model.joblib"
TEST_PATH = ROOT / "data" / "processed" / "test_features.csv"
MONITOR_DIR = ROOT / "monitoring"
LABEL_PATH = MONITOR_DIR / "monitoring_labels.csv"
API_URL = "http://127.0.0.1:8000/predict"
MAX_ROWS = 100  # classroom-sized batch; enough for PSI/KS, quick to send
MONITOR_DIR.mkdir(parents=True, exist_ok=True)

# Load the saved schema so the batch always matches what the model expects.
bundle = joblib.load(MODEL_PATH)
feature_columns = bundle["feature_columns"]
target_column = bundle["target_column"]

test_df = pd.read_csv(TEST_PATH)
missing = [c for c in feature_columns if c not in test_df.columns]
if missing:
    raise ValueError(f"Test data is missing features: {missing}")
if target_column not in test_df.columns:
    raise ValueError(f"Target column {target_column} is missing.")

# The earlier practicals preserve chronological order.
# Use the latest rows as a simulated incoming monitoring batch.
batch = test_df.tail(min(MAX_ROWS, len(test_df))).copy()

label_rows = []  # delayed ground truth, saved separately from requests
success_count = 0
for position, (_, row) in enumerate(batch.iterrows(), start=1):
    # Unique, ordered ID: monitor_model.py selects events with this prefix
    # and joins them to labels on event_id.
    event_id = f"monitor-{position:05d}"

    # Missing feature -> JSON null (the Pipeline's imputer will handle it).
    feature_values = {}
    for name in feature_columns:
        value = row[name]
        feature_values[name] = None if pd.isna(value) else float(value)

    payload = {
        "event_id": event_id,
        "features": feature_values
    }
    request = Request(
        API_URL,
        data=json.dumps(payload, allow_nan=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urlopen(request, timeout=30) as response:
            result = json.loads(response.read().decode("utf-8"))
        # Only now (after a successful prediction) record the actual value
        # that the target hour eventually produced.
        label_rows.append({
            "event_id": event_id,
            "actual_target": float(row[target_column]),
            "predicted_target": float(result["predicted_pm25_next_hour"]),
        })
        success_count += 1
    except (HTTPError, URLError, TimeoutError) as error:
        # One bad request must not abort the whole monitoring batch.
        print(f"Request {event_id} failed:", error)

pd.DataFrame(label_rows).to_csv(LABEL_PATH, index=False)
print("Requests sent successfully:", success_count)
print("Actual labels saved separately:", LABEL_PATH)
print("API URL:", API_URL)
