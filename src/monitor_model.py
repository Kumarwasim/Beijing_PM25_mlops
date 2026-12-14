"""
Practical 14 - Monitoring analysis: drift + delayed-label performance.

Purpose:
    Compare the newest logged prediction requests (monitoring events from
    send_monitoring_batch.py) against the training-period reference data:

      * Data-quality checks  - missing %, duplicate rows.
      * Feature drift (data drift)  - PSI (binned magnitude) + KS test
        (largest CDF separation + p-value) per feature vs reference.
      * Prediction drift     - PSI of model outputs: reference predictions
        (model applied to training features) vs current predictions.
      * Performance          - MAE/RMSE after joining each prediction to
        its delayed actual target on event_id.

Outputs (monitoring/reports/):
    feature_drift_report.csv, monitoring_summary.json,
    labeled_predictions.csv, feature_distribution_comparison.png,
    prediction_distribution_comparison.png

Interpretation guardrails (manual 8.4/10):
    PSI thresholds (<0.10 low, 0.10-0.20 moderate, >=0.20 notable) are
    heuristics, not retraining triggers. A small KS p-value with a large
    sample can flag practically tiny changes. Drift != model failure:
    only rising error after labels arrive suggests performance problems
    (possibly concept drift), and even then the cause must be investigated.

Adaptation: our reference file is train_features.csv (manual: train.csv).
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "pm25_model.joblib"
TRAIN_PATH = ROOT / "data" / "processed" / "train_features.csv"
EVENT_PATH = ROOT / "monitoring" / "prediction_events.jsonl"
LABEL_PATH = ROOT / "monitoring" / "monitoring_labels.csv"
OUT_DIR = ROOT / "monitoring" / "reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Load the model package and reference (training-period) data.
# Reference = what the deployed model was developed on (manual 2.7).
# --------------------------------------------------------------------------
bundle = joblib.load(MODEL_PATH)
pipeline = bundle["pipeline"]
features = bundle["feature_columns"]
target = bundle["target_column"]
reference_df = pd.read_csv(TRAIN_PATH)
reference = reference_df[features]

# --------------------------------------------------------------------------
# Load ONLY the batch events created by send_monitoring_batch.py
# (event_id prefix "monitor-"), excluding earlier manual API tests.
# --------------------------------------------------------------------------
events = []
with EVENT_PATH.open("r", encoding="utf-8") as file:
    for line in file:
        if not line.strip():
            continue
        event = json.loads(line)
        if str(event.get("event_id", "")).startswith("monitor-"):
            events.append(event)
if not events:
    raise ValueError("No monitoring batch events were found.")

# Current inputs/predictions, kept in the model's feature order.
current = pd.DataFrame(
    [event["features"] for event in events],
    columns=features
)
current_predictions = np.array(
    [event["prediction"] for event in events],
    dtype=float
)


# --------------------------------------------------------------------------
# Population Stability Index (PSI), manual 3.2:
#   bin edges from reference quantiles; per bin contribution
#   (cur% - ref%) * ln(cur% / ref%), summed. Epsilon smoothing avoids
#   log/division by zero for empty bins.
# --------------------------------------------------------------------------
def calculate_psi(reference_values, current_values, bins=10):
    ref = pd.Series(reference_values).dropna().astype(float).to_numpy()
    cur = pd.Series(current_values).dropna().astype(float).to_numpy()
    if len(ref) < 2 or len(cur) < 2:
        return np.nan
    if np.isclose(np.min(ref), np.max(ref)):
        return np.nan  # constant reference feature: PSI not assessable
    edges = np.unique(
        np.quantile(ref, np.linspace(0, 1, bins + 1))
    )
    if len(edges) < 3:
        return np.nan
    inner_edges = edges[1:-1]
    ref_bins = np.digitize(ref, inner_edges)
    cur_bins = np.digitize(cur, inner_edges)

    bin_count = len(inner_edges) + 1
    epsilon = 0.0001
    ref_pct = (
        np.bincount(ref_bins, minlength=bin_count) + epsilon
    ) / (len(ref) + epsilon * bin_count)
    cur_pct = (
        np.bincount(cur_bins, minlength=bin_count) + epsilon
    ) / (len(cur) + epsilon * bin_count)
    return float(np.sum(
        (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
    ))


def psi_level(value):
    """Heuristic label for a PSI score (manual 3.3) - not a hard rule."""
    if pd.isna(value):
        return "Not assessed"
    if value < 0.10:
        return "Low shift"
    if value < 0.20:
        return "Moderate shift"
    return "Notable shift"


# --------------------------------------------------------------------------
# 1. Data-quality and feature-drift report (one row per feature).
#    KS two-sample test complements PSI (manual 3.5): statistic = largest
#    CDF gap; p-value must be read with sample size in mind.
# --------------------------------------------------------------------------
rows = []
for feature in features:
    ref_values = reference[feature]
    cur_values = current[feature]
    psi = calculate_psi(ref_values, cur_values)
    ref_clean = ref_values.dropna()
    cur_clean = cur_values.dropna()
    if len(ref_clean) >= 2 and len(cur_clean) >= 2:
        ks_result = ks_2samp(ref_clean, cur_clean)
        ks_statistic = float(ks_result.statistic)
        ks_pvalue = float(ks_result.pvalue)
    else:
        ks_statistic = np.nan
        ks_pvalue = np.nan
    rows.append({
        "feature": feature,
        "reference_missing_pct": float(ref_values.isna().mean() * 100),
        "current_missing_pct": float(cur_values.isna().mean() * 100),
        "PSI": psi,
        "PSI_interpretation": psi_level(psi),
        "KS_statistic": ks_statistic,
        "KS_pvalue": ks_pvalue
    })
feature_report = pd.DataFrame(rows)
feature_report.to_csv(
    OUT_DIR / "feature_drift_report.csv", index=False
)

# --------------------------------------------------------------------------
# 2. Prediction drift: model outputs on reference vs current batch.
#    (Reference predictions are in-sample - used only as a classroom
#    distribution baseline, per manual 8.4, not as an accuracy estimate.)
# --------------------------------------------------------------------------
reference_predictions = pipeline.predict(reference)
prediction_psi = calculate_psi(
    reference_predictions, current_predictions
)

# --------------------------------------------------------------------------
# 3. Data-quality counts for the current batch.
# --------------------------------------------------------------------------
reference_duplicates = int(reference.duplicated().sum())
current_duplicates = int(current.duplicated().sum())
current_missing_cells = int(current.isna().sum().sum())

# --------------------------------------------------------------------------
# 4. Join delayed actual values using the unique event identifier.
#    This simulates labels arriving one hour after each forecast.
# --------------------------------------------------------------------------
labels = pd.read_csv(LABEL_PATH)
prediction_table = pd.DataFrame({
    "event_id": [event["event_id"] for event in events],
    "prediction": current_predictions
})
joined = prediction_table.merge(labels, on="event_id", how="inner")

if len(joined) == 0:
    raise ValueError("No matching actual labels were found.")

mae = float(mean_absolute_error(
    joined["actual_target"], joined["prediction"]
))
rmse = float(np.sqrt(mean_squared_error(
    joined["actual_target"], joined["prediction"]
)))
joined.to_csv(OUT_DIR / "labeled_predictions.csv", index=False)

# --------------------------------------------------------------------------
# 5. Machine-readable summary for dashboards/alerts/further practicals.
# --------------------------------------------------------------------------
summary = {
    "reference_rows": int(len(reference)),
    "current_prediction_events": int(len(current)),
    "reference_duplicate_rows": reference_duplicates,
    "current_duplicate_rows": current_duplicates,
    "current_missing_cells": current_missing_cells,
    "features_with_moderate_or_notable_PSI": int(
        feature_report["PSI"].ge(0.10).sum()
    ),
    "prediction_PSI": prediction_psi,
    "prediction_PSI_interpretation": psi_level(prediction_psi),
    "labeled_predictions": int(len(joined)),
    "MAE_after_labels_available": mae,
    "RMSE_after_labels_available": rmse
}
(OUT_DIR / "monitoring_summary.json").write_text(
    json.dumps(summary, indent=4, allow_nan=False),
    encoding="utf-8"
)

# --------------------------------------------------------------------------
# 6. Visual comparison: first feature + predictions (reference vs current).
#    Statistics alone can mislead - always inspect the shapes too.
# --------------------------------------------------------------------------
feature_to_plot = features[0]
plt.figure(figsize=(9, 5))
plt.hist(
    reference[feature_to_plot].dropna(),
    bins=25, alpha=0.55, density=True,
    label="Reference training data"
)
plt.hist(
    current[feature_to_plot].dropna(),
    bins=25, alpha=0.55, density=True,
    label="Current monitoring requests"
)
plt.title(f"Reference vs Current: {feature_to_plot}")
plt.xlabel(feature_to_plot)
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "feature_distribution_comparison.png", dpi=150)
plt.close()

plt.figure(figsize=(9, 5))
plt.hist(
    reference_predictions, bins=25, alpha=0.55,
    density=True, label="Reference predictions"
)
plt.hist(
    current_predictions, bins=25, alpha=0.55,
    density=True, label="Current predictions"
)
plt.title("Reference vs Current PM2.5 Predictions")
plt.xlabel("Predicted PM2.5 one hour ahead")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "prediction_distribution_comparison.png", dpi=150)
plt.close()

print("Monitoring analysis completed.")
print("Feature report:", OUT_DIR / "feature_drift_report.csv")
print("Summary:", OUT_DIR / "monitoring_summary.json")
print("Prediction MAE:", round(mae, 3))
print("Prediction RMSE:", round(rmse, 3))
print("Prediction PSI:", prediction_psi)
print("Reports saved in:", OUT_DIR)
