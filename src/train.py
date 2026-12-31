"""Tune the four classifiers using only training rows. Run with python -m src.train."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .datasets import ROOT, SEED, UCI_IDS, training_data
from .preprocessing import build_preprocessor, training_folds

REPORTS = ROOT / "reports" / "modeling"
MODELS = ROOT / "models"


def model_specs():
    """Each entry supplies an estimator, scaling choice and a small search grid."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=3000, random_state=SEED), True,
            {"C": [0.001, 0.01, 0.1, 1, 10, 100]},
        ),
        "SVM": (
            SVC(kernel="rbf", random_state=SEED), True,
            {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1), False,
            {"max_depth": [5, None], "min_samples_leaf": [1, 3, 6],
             "max_features": ["sqrt", 0.7]},
        ),
        "XGBoost": (
            XGBClassifier(objective="binary:logistic", tree_method="hist",
                          random_state=SEED, n_jobs=1), False,
            {"n_estimators": [75, 200], "learning_rate": [0.05, 0.15],
             "max_depth": [2, 4], "min_child_weight": [1, 4]},
        ),
    }


def tune_dataset(name: str, train: pd.DataFrame) -> tuple[Pipeline, pd.DataFrame, pd.DataFrame]:
    """Compare each family's best configuration and refit only the winner."""
    X = train.drop(columns="target")
    y = train["target"]
    cv = training_folds()
    if set(y.unique()) != {0, 1} or y.value_counts().min() < cv.n_splits:
        raise ValueError(f"{name}: need both binary classes with at least five rows each.")
    # Reuse the exact indices across all candidates, without sharing fitted steps.
    folds = list(cv.split(X, y))
    candidates = []
    finalists = []
    pipelines = {}
    for family, (model, scale, grid) in model_specs().items():
        print(f"Searching {name} / {family} ...", flush=True)
        pipeline = Pipeline([
            ("preprocess", build_preprocessor(name, X, scale_numeric=scale)),
            ("model", model),
        ])
        search = GridSearchCV(
            pipeline, {f"model__{key}": values for key, values in grid.items()},
            scoring="roc_auc", cv=folds, refit=False, error_score="raise", n_jobs=1,
        )
        search.fit(X, y)
        scores = search.cv_results_
        for index, params in enumerate(scores["params"]):
            fold_scores = {
                f"fold_{k + 1}": scores[f"split{k}_test_score"][index]
                for k in range(len(folds))
            }
            if not np.isfinite(list(fold_scores.values())).all():
                raise ValueError(f"{name} / {family}: invalid validation score.")
            row = {
                "dataset": name, "model": family,
                "params": json.dumps({k.removeprefix("model__"): v for k, v in params.items()}),
                "mean_roc_auc": scores["mean_test_score"][index],
                "std_roc_auc": scores["std_test_score"][index],
                **fold_scores,
            }
            candidates.append(row)
            if index == search.best_index_:
                finalists.append(row)
        pipelines[family] = clone(pipeline).set_params(**search.best_params_)
        print(f"  Best mean validation ROC-AUC {search.best_score_:.6f}", flush=True)

    # Stable ordering breaks exact ties by the order declared in model_specs.
    comparison = pd.DataFrame(finalists).sort_values(
        "mean_roc_auc", ascending=False, kind="stable", ignore_index=True
    )
    comparison.insert(2, "selected", comparison.index == 0)
    winner = pipelines[comparison.at[0, "model"]]
    winner.fit(X, y)
    return winner, comparison, pd.DataFrame(candidates)


def save_winner(winner: Pipeline, features: pd.DataFrame, path: Path) -> None:
    """Check that a joblib round trip preserves scores on a few training rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(winner, path, compress=3)
    restored = joblib.load(path)
    sample = features.head(10)
    method = "decision_function" if hasattr(winner, "decision_function") else "predict_proba"
    np.testing.assert_allclose(getattr(restored, method)(sample), getattr(winner, method)(sample))


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    comparisons, searches = [], []
    for name in UCI_IDS:
        train, _ = training_data(name)
        winner, comparison, candidates = tune_dataset(name, train)
        save_winner(winner, train.drop(columns="target"), MODELS / f"{name}.joblib")
        comparisons.append(comparison)
        searches.append(candidates)
    summary = pd.concat(comparisons, ignore_index=True)
    summary.to_csv(REPORTS / "comparison.csv", index=False)
    pd.concat(searches, ignore_index=True).to_csv(REPORTS / "candidates.csv", index=False)
    print(summary[["dataset", "model", "selected", "mean_roc_auc", "std_roc_auc"]].to_string(index=False))


if __name__ == "__main__":
    main()
