"""Load UCI features and labels, then reserve a reproducible test set."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
TEST_SIZE = 0.20
UCI_IDS = {"heart": 45, "diabetes": 529, "breast_cancer": 17}


def binary_target(name: str, labels: pd.Series) -> pd.Series:
    """Reject unknown or missing labels instead of counting them as negatives."""
    if name == "heart":
        if str(labels.name).strip().lower() != "num":
            raise ValueError("Expected the processed heart disease target 'num'.")
        values = pd.to_numeric(labels, errors="raise")
        result = values.map({0: 0, 1: 1, 2: 1, 3: 1, 4: 1})
    else:
        mapping = {
            "diabetes": {"negative": 0, "positive": 1},
            "breast_cancer": {"b": 0, "m": 1},
        }[name]
        result = labels.astype("string").str.strip().str.lower().map(mapping)
    if result.isna().any() or result.nunique() != 2:
        raise ValueError(f"{name}: missing, unexpected or single-class target. Check UCI labels.")
    return result.astype(int).rename("target")


def load_uci(name: str) -> pd.DataFrame:
    """Use UCI's feature role to exclude identifiers such as the sample ID."""
    dataset = fetch_ucirepo(id=UCI_IDS[name])
    features = dataset.data.features.copy()
    targets = dataset.data.targets
    if targets.shape[1] != 1 or not targets.index.equals(features.index):
        raise ValueError(f"{name}: expected one target aligned with the feature rows.")
    features.columns = features.columns.str.strip().str.lower().str.replace(
        r"\s+", "_", regex=True
    )
    if not features.columns.is_unique or {"target", "id"}.intersection(features.columns):
        raise ValueError(f"{name}: check for duplicated names, identifiers or target leakage.")
    # Standardize missing markers without estimating replacement values.
    features = features.replace(r"^\s*\??\s*$", float("nan"), regex=True)
    features["target"] = binary_target(name, targets.iloc[:, 0])
    return features


def numeric_columns(name: str, features: pd.DataFrame) -> list[str]:
    """A numeric storage type does not make a category code a measurement."""
    if name == "heart":
        return ["age", "trestbps", "chol", "thalach", "oldpeak"]
    if name == "diabetes":
        return ["age"]
    return list(features.columns)


def training_data(name: str, data_dir: Path = ROOT / "data") -> tuple[pd.DataFrame, dict]:
    """Create each split once. Subsequent EDA runs read only training rows."""
    folder = data_dir / name
    if not folder.exists():
        raw = load_uci(name)
        # Check duplicates after binarization, before a copy can land on each side.
        unique = raw.drop_duplicates()
        train, test = train_test_split(
            unique, test_size=TEST_SIZE, stratify=unique["target"], random_state=SEED
        )
        audit = {
            "uci_id": UCI_IDS[name],
            "source_rows": len(raw),
            "duplicates_removed": len(raw) - len(unique),
            "train_rows": len(train),
            "test_rows": len(test),
            "seed": SEED,
            "test_fraction": TEST_SIZE,
        }
        # Publish only complete splits, even if a run is interrupted.
        data_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=data_dir) as temp:
            staged = Path(temp) / name
            staged.mkdir()
            train.to_csv(staged / "train.csv", index=False)
            test.to_csv(staged / "test.csv", index=False)
            (staged / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
            staged.rename(folder)

    audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
    if (audit["uci_id"], audit["seed"], audit["test_fraction"]) != (UCI_IDS[name], SEED, TEST_SIZE):
        raise ValueError(f"{name}: cached split differs from the current configuration.")
    if not (folder / "test.csv").is_file():
        raise FileNotFoundError(f"{name}: the reserved test file is missing.")
    train = pd.read_csv(folder / "train.csv", float_precision="round_trip")
    if len(train) != audit["train_rows"] or train.duplicated().any():
        raise ValueError(f"{name}: check the integrity of the saved training file.")
    return train, audit
