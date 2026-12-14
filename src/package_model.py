"""
Practical 09 - Model Packaging and Reproducibility.

Purpose (comment for every practical):
    Turn the Ridge model trained in Practical 05 into a reusable *package*:
    a Joblib file containing the fitted preprocessing+regression Pipeline
    together with its feature schema, plus a human-readable metadata.json
    and an MLflow run recording how the package was produced.

Key idea - training vs inference:
    Training happens HERE, once. Later programs (predict_with_package.py,
    the FastAPI app in Practical 10) only *load* this package and call
    predict(); they never call fit() again.
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import platform

import joblib
import mlflow
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------
# 1. Project and file configuration
#    Adapted to THIS project (manual section 3.3): Practical 04 produced
#    train_features.csv / validation_features.csv / test_features.csv with
#    target column "target_pm25_next_hour" (not train.csv / PM2.5_next_hour).
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "processed" / "train_features.csv"
TEST_PATH = ROOT / "data" / "processed" / "test_features.csv"
MODEL_DIR = ROOT / "models"
TARGET = "target_pm25_next_hour"
FINAL_ALPHA = 1.0  # fixed course baseline (manual 5.1) - not test-tuned
# Numeric columns that must NOT be predictors (ids / future information).
# Empty here: our split files only contain the 4 intended numeric features.
EXCLUDED_FEATURES = []
MODEL_DIR.mkdir(exist_ok=True)

# --------------------------------------------------------------------------
# 2. Load the prepared training and test data
# --------------------------------------------------------------------------
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)
if TARGET not in train_df.columns or TARGET not in test_df.columns:
    raise ValueError(f"Target column '{TARGET}' is missing.")

# Rows without a known target cannot be used for supervised learning.
train_df = train_df.dropna(subset=[TARGET]).copy()
test_df = test_df.dropna(subset=[TARGET]).copy()

# --------------------------------------------------------------------------
# 3. Select numeric predictors, excluding the target and excluded columns
#    The resulting list AND its order are part of the saved schema: the
#    model was trained with columns in exactly this order.
# --------------------------------------------------------------------------
numeric_columns = train_df.select_dtypes(include="number").columns.tolist()
feature_columns = [
    col for col in numeric_columns
    if col != TARGET and col not in EXCLUDED_FEATURES
]
# Safety net: never silently package a model with no inputs.
if not feature_columns:
    raise ValueError("No numeric predictor columns were found.")
missing_test_features = [
    col for col in feature_columns if col not in test_df.columns
]
if missing_test_features:
    raise ValueError(
        f"Test data is missing required features: {missing_test_features}"
    )
print("Feature columns (schema order):", feature_columns)

X_train = train_df[feature_columns]
y_train = train_df[TARGET]
X_test = test_df[feature_columns]
y_test = test_df[TARGET]

# --------------------------------------------------------------------------
# 4. Create one reusable preprocessing-and-model pipeline
#    Imputer + scaler live INSIDE the pipeline so prediction applies the
#    exact training-time transformations (fitted on train rows only).
# --------------------------------------------------------------------------
pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("regressor", Ridge(alpha=FINAL_ALPHA))
])

# --------------------------------------------------------------------------
# 5. Fit only on training data and evaluate on test data
# --------------------------------------------------------------------------
pipeline.fit(X_train, y_train)
predictions = pipeline.predict(X_test)
mae = float(mean_absolute_error(y_test, predictions))
rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))

# --------------------------------------------------------------------------
# 6. Create SHA-256 fingerprints of the input CSV files
#    A hash is a fingerprint of exact content - it identifies *which* data
#    produced the model, but it is NOT a backup of the data (DVC is).
# --------------------------------------------------------------------------


def sha256_file(file_path):
    """Return the SHA-256 hex digest of a file, read in 1 MB blocks."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


train_hash = sha256_file(TRAIN_PATH)
test_hash = sha256_file(TEST_PATH)

# --------------------------------------------------------------------------
# 7. Save the fitted pipeline and its expected input schema (serialization)
#    The bundle saves model + feature order + target + settings together,
#    so a loader can never accidentally feed columns in the wrong order.
# --------------------------------------------------------------------------
model_bundle = {
    "pipeline": pipeline,
    "feature_columns": feature_columns,
    "target_column": TARGET,
    "model_name": "Ridge",
    "hyperparameters": {"alpha": FINAL_ALPHA}
}
model_path = MODEL_DIR / "pm25_model.joblib"
joblib.dump(model_bundle, model_path)  # serialization: object -> file

# --------------------------------------------------------------------------
# 8. Record readable information about this model package in MLflow
#    Adaptation: the manual's mlruns *file store* is blocked by MLflow
#    3.18 ("filesystem tracking backend in maintenance mode"). Practical 08
#    of THIS project already uses the SQLite store mlflow.db, so we log
#    into that same store/experiment - run name, params, metrics, tags and
#    artifacts are exactly as the manual requires.
# --------------------------------------------------------------------------
mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
mlflow.set_experiment("Beijing_PM25_Forecasting")

with mlflow.start_run(run_name="Final_Ridge_Model_Package") as run:
    # Metadata: everything a future reader needs to reproduce/identify
    # this package without loading the binary model file.
    metadata = {
        "project": "Beijing PM2.5 one-hour-ahead forecasting",
        "station": "Aotizhongxin",
        "target_column": TARGET,
        "feature_columns": feature_columns,
        "model_name": "Ridge",
        "alpha": FINAL_ALPHA,
        "training_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "MAE": mae,
        "RMSE": rmse,
        "training_csv_sha256": train_hash,
        "test_csv_sha256": test_hash,
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mlflow_run_id": run.info.run_id
    }
    metadata_path = MODEL_DIR / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )
    # Record settings and evaluation results in MLflow.
    mlflow.log_params({
        "model": "Ridge",
        "alpha": FINAL_ALPHA,
        "target": TARGET,
        "feature_count": len(feature_columns)
    })
    mlflow.log_metrics({"MAE": mae, "RMSE": rmse})
    mlflow.set_tags({
        "station": "Aotizhongxin",
        "purpose": "final model package",
        "forecast_horizon": "1 hour"
    })
    # Store the Joblib package and metadata as MLflow artifacts.
    mlflow.log_artifact(str(model_path), artifact_path="model_package")
    mlflow.log_artifact(str(metadata_path), artifact_path="model_package")

print("Model packaging completed.")
print("Model file:", model_path)
print("Metadata file:", metadata_path)
print("MAE:", round(mae, 3))
print("RMSE:", round(rmse, 3))
print("Number of features:", len(feature_columns))
