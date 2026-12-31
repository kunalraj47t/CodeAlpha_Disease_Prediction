"""Final held-out evaluation. No fitting, threshold tuning or feature selection."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, brier_score_loss, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)

from .calibrate import FROZEN, REPORTS
from .datasets import ROOT, UCI_IDS


def evaluate_scores(y, scores, threshold):
    """Use the frozen cutoff for labels and continuous probabilities for AUC."""
    labels = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, labels, labels=[0, 1]).ravel()
    metrics = {
        "threshold": threshold, "n": len(y), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": accuracy_score(y, labels),
        "precision": precision_score(y, labels, zero_division=0),
        "recall": recall_score(y, labels), "f1": f1_score(y, labels),
        "specificity": tn / (tn + fp), "roc_auc": roc_auc_score(y, scores),
        "brier": brier_score_loss(y, scores),
    }
    # A fixed reference point illustrates the cost of prioritizing recall.
    _, fp_ref, fn_ref, _ = confusion_matrix(y, scores >= 0.5, labels=[0, 1]).ravel()
    metrics.update({"fp_at_0.5": fp_ref, "fn_at_0.5": fn_ref})
    fpr, tpr, _ = roc_curve(y, scores)
    roc = pd.DataFrame({"fpr": fpr, "tpr": tpr})
    # Show the sample size of each nonempty bin to avoid overstating precision.
    bins = pd.cut(scores, np.linspace(0, 1, 6), include_lowest=True, labels=False)
    calibration = pd.DataFrame({"probability": scores, "target": np.asarray(y)})
    reliability = calibration.groupby(bins).agg(
        count=("target", "size"), mean_probability=("probability", "mean"),
        positive_fraction=("target", "mean"),
    ).reset_index(names="bin")
    return metrics, roc, reliability


def main():
    rules = pd.read_csv(REPORTS / "training_thresholds.csv", index_col="dataset",
                        float_precision="round_trip")
    # Check every saved decision rule before reading any test records.
    bundles = {}
    for name in UCI_IDS:
        bundle = joblib.load(FROZEN / f"{name}.joblib")
        if (bundle["dataset"] != name or bundle["threshold"] != rules.at[name, "threshold"]
                or list(bundle["model"].classes_) != [0, 1]):
            raise ValueError(f"{name}: inconsistent frozen model and training report.")
        bundles[name] = bundle

    totals, curves, bins = [], [], []
    for name, bundle in bundles.items():
        folder = ROOT / "data" / name
        audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
        test = pd.read_csv(folder / "test.csv", float_precision="round_trip")
        y = test.pop("target")
        if (len(test) != audit["test_rows"] or list(test.columns) != bundle["features"]
                or set(y.unique()) != {0, 1}):
            raise ValueError(f"{name}: unexpected holdout schema, row count or labels.")
        scores = bundle["model"].predict_proba(test)[:, 1]
        metrics, roc, reliability = evaluate_scores(y, scores, bundle["threshold"])
        totals.append({"dataset": name, **metrics})
        curves.append(roc.assign(dataset=name))
        bins.append(reliability.assign(dataset=name))
    summary = pd.DataFrame(totals)
    summary.to_csv(REPORTS / "test_metrics.csv", index=False)
    pd.concat(curves).to_csv(REPORTS / "roc.csv", index=False)
    pd.concat(bins).to_csv(REPORTS / "reliability.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
