"""Freeze calibrated models and decision rules using only training records."""

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss, precision_recall_curve, recall_score

from .datasets import ROOT, SEED, UCI_IDS, training_data
from .preprocessing import training_folds

MODELS = ROOT / "models"
FROZEN = MODELS / "calibrated"
REPORTS = ROOT / "reports" / "evaluation"
RECALL_TARGET = 0.95
REPEATS = 15


def select_threshold(y, scores, target=RECALL_TARGET):
    """Maximize precision subject to the recall floor, then recall, then cutoff."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    # The final precision/recall pair has no corresponding threshold.
    choices = pd.DataFrame({"threshold": thresholds, "precision": precision[:-1],
                            "recall": recall[:-1]})
    floor = max(target, recall_score(y, scores >= 0.5))
    eligible = choices[choices.recall >= floor]
    best = eligible.sort_values(["precision", "recall", "threshold"], ascending=False).iloc[0]
    return best.to_dict()


def calibrated_model(pipeline):
    # Cloning discards Phase 3 fitted parameters and keeps its selected settings.
    # The sigmoid sees inner out-of-fold scores. The pipeline then fits all rows
    # passed to fit(), which exclude the outer validation fold.
    return CalibratedClassifierCV(
        estimator=clone(pipeline), method="sigmoid", cv=training_folds(), ensemble=False
    )


def training_predictions(pipeline, X, y, repeats=REPEATS):
    """Collect calibrated out-of-fold probabilities and held-out feature effects."""
    oof = np.full(len(y), np.nan)
    raw = np.full(len(y), np.nan)
    effects = []
    for fold, (fit, valid) in enumerate(training_folds().split(X, y), start=1):
        model = calibrated_model(pipeline).fit(X.iloc[fit], y.iloc[fit])
        features, labels = X.iloc[valid], y.iloc[valid]
        oof[valid] = model.predict_proba(features)[:, 1]
        # The uncalibrated SVM has no probability output for a Brier comparison.
        base = model.calibrated_classifiers_[0].estimator
        if hasattr(base, "predict_proba"):
            raw[valid] = base.predict_proba(features)[:, 1]

        # Shuffle one original column at a time, before one-hot encoding. A drop
        # in negative Brier score equals an increase in squared probability error.
        result = permutation_importance(
            model, features, labels, scoring="neg_brier_score", n_repeats=repeats,
            random_state=SEED + fold, n_jobs=1,
        )
        effects.append(result.importances_mean)
    if not np.isfinite(oof).all() or not ((0 <= oof) & (oof <= 1)).all():
        raise ValueError("Incomplete or invalid out-of-fold probabilities.")
    importance = pd.DataFrame({
        "feature": X.columns, "brier_increase": np.mean(effects, axis=0),
        "fold_sd": np.std(effects, axis=0),
    }).sort_values("brier_increase", ascending=False)
    return oof, raw, importance


def main():
    FROZEN.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    rows, effects = [], []
    for name in UCI_IDS:
        print(f"Calibrating {name} and measuring feature importance...", flush=True)
        train, _ = training_data(name)
        X, y = train.drop(columns="target"), train["target"]
        pipeline = joblib.load(MODELS / f"{name}.joblib")
        oof, raw, importance = training_predictions(pipeline, X, y)
        selected = select_threshold(y, oof)
        rows.append({
            "dataset": name, **selected, "recall_at_0.5": recall_score(y, oof >= 0.5),
            "brier_before": brier_score_loss(y, raw) if np.isfinite(raw).all() else np.nan,
            "brier_after": brier_score_loss(y, oof),
        })
        importance.insert(0, "dataset", name)
        effects.append(importance)
        # Refit the same recipe on the full training split for final inference.
        bundle = {"dataset": name, "model": calibrated_model(pipeline).fit(X, y),
                  "threshold": selected["threshold"], "features": list(X.columns)}
        path = FROZEN / f"{name}.joblib"
        joblib.dump(bundle, path, compress=3)
        restored = joblib.load(path)
        np.testing.assert_allclose(restored["model"].predict_proba(X),
                                   bundle["model"].predict_proba(X))
    summary = pd.DataFrame(rows)
    summary.to_csv(REPORTS / "training_thresholds.csv", index=False)
    pd.concat(effects).to_csv(REPORTS / "importance.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
