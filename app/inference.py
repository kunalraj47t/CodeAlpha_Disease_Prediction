"""Read only the project's trusted, calibrated Phase 4 bundles."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .inputs import CHOICES, EXAMPLES, LABELS

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models" / "calibrated"
RANGES = json.loads((ROOT / "app/training_ranges.json").read_text(encoding="utf-8"))


def load_bundle(name):
    if name not in EXAMPLES:
        raise ValueError("Unknown dataset.")
    bundle = joblib.load(MODELS / f"{name}.joblib")
    model = bundle["model"]
    if (bundle["dataset"] != name or set(bundle["features"]) != set(EXAMPLES[name])
            or list(model.feature_names_in_) != bundle["features"]
            or list(model.classes_) != [0, 1] or not 0 < bundle["threshold"] < 1):
        raise ValueError("Unexpected model schema or threshold.")
    return bundle


def predict(bundle, values):
    """Validate one submission, then apply the saved rule at full precision."""
    name = bundle["dataset"]
    if set(values) != set(bundle["features"]):
        raise ValueError("Please complete all fields for this model.")
    outside = []
    for key, value in values.items():
        if key in CHOICES:
            if value not in CHOICES[key]:
                raise ValueError(f"Select a valid option for {LABELS[key]}.")
        else:
            low, high = RANGES[name][key]
            if (not isinstance(value, (int, float)) or not np.isfinite(value)
                    or value < 0 or (low > 0 and value == 0)):
                raise ValueError(f"Check the value for {LABELS[key]}.")
            if not low <= value <= high:
                outside.append(LABELS[key])
    X = pd.DataFrame([values], columns=bundle["features"])
    p = float(bundle["model"].predict_proba(X)[0, 1])
    if not 0 <= p <= 1:
        raise ValueError("The model did not return a valid probability.")
    return p, p >= bundle["threshold"], outside
