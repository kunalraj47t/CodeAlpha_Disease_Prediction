"""Reusable preprocessing for the three disease classification tasks."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .datasets import SEED, UCI_IDS, numeric_columns


def training_folds() -> StratifiedKFold:
    """Use the same reproducible validation partitions for every model."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def build_preprocessor(
    name: str, features: pd.DataFrame, *, scale_numeric: bool
) -> ColumnTransformer:
    """Return an unfitted transformer. Only column names determine the branches."""
    if name not in UCI_IDS:
        raise ValueError(f"Unknown dataset: {name}")
    if not features.columns.is_unique or {"target", "id"}.intersection(features.columns):
        raise ValueError("Provide unique feature columns without the target or ID.")

    numeric = numeric_columns(name, features)
    categorical = [column for column in features if column not in numeric]
    # Logistic regression and SVM use standardized measurements. Tree models
    # split on ordered values and can keep measurements in their original units.
    measurements = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler() if scale_numeric else "passthrough"),
    ])
    branches = [("numeric", measurements, numeric)]
    if categorical:
        # Keep every level, so an unseen category (all zeros) is distinguishable
        # from every known category. Dense output is small for these datasets.
        categories = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        branches.append(("categorical", categories, categorical))

    # Preserve row indices and readable names for inspection and explainability.
    return ColumnTransformer(branches, remainder="drop").set_output(transform="pandas")
