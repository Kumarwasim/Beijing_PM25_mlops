"""
Practical 09 - Package verification.

Purpose:
    Load the SAME saved package twice into two independent in-memory
    copies, run both on identical inputs, and confirm the predictions
    match (np.allclose, tolerant to floating-point noise). Matching
    output proves the file on disk - not some in-memory variable - is
    what produces the predictions, and that loading is reproducible.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "pm25_model.joblib"
TEST_PATH = ROOT / "data" / "processed" / "test_features.csv"

# Load the same saved package twice (two separate objects from one file).
bundle_one = joblib.load(MODEL_PATH)
bundle_two = joblib.load(MODEL_PATH)

# Both copies receive exactly the same feature table, in schema order.
test_df = pd.read_csv(TEST_PATH)
features = bundle_one["feature_columns"]
X = test_df[features]

predictions_one = bundle_one["pipeline"].predict(X)
predictions_two = bundle_two["pipeline"].predict(X)

# allclose (not ==) because floating-point arithmetic can differ minutely.
match = np.allclose(predictions_one, predictions_two)
print("Repeat predictions match:", match)
if not match:
    raise AssertionError("Predictions from the saved package do not match.")
