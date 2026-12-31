"""Fast offline checks for model selection and serialization."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

from src.train import model_specs, save_winner, tune_dataset


class TrainingTests(unittest.TestCase):
    def test_search_sizes(self):
        sizes = {name: len(ParameterGrid(grid)) for name, (_, _, grid) in model_specs().items()}
        self.assertEqual(sizes, {"Logistic Regression": 6, "SVM": 12,
                                 "Random Forest": 12, "XGBoost": 16})

    def test_selection_and_round_trip(self):
        # Test the same four classifier classes with a smaller grid for speed.
        specs = {}
        for family, (estimator, scale, grid) in model_specs().items():
            tiny = {key: values[:1] for key, values in grid.items()}
            if "n_estimators" in estimator.get_params():
                tiny["n_estimators"] = [4]
            specs[family] = estimator, scale, tiny
        specs["Logistic Regression"][2]["C"] = [0.01, 1.0]
        rng = np.random.default_rng(42)
        train = pd.DataFrame({
            "age": rng.permutation(np.arange(20, 70)),
            "polyuria": rng.choice(["No", "Yes"], size=50),
            "target": [0, 1] * 25,
        })
        train.loc[0, "polyuria"] = np.nan
        with patch("src.train.model_specs", return_value=specs), redirect_stdout(StringIO()):
            winner, summary, candidates = tune_dataset("diabetes", train)
        self.assertEqual(len(candidates), 5)
        self.assertEqual(len(summary), 4)
        self.assertEqual(summary.selected.sum(), 1)
        self.assertEqual(summary.loc[summary.selected, "mean_roc_auc"].item(),
                         candidates.mean_roc_auc.max())
        self.assertIsInstance(winner["model"], type(specs[summary.at[0, "model"]][0]))
        folds = candidates.filter(regex=r"^fold_")
        self.assertEqual(folds.shape[1], 5)
        np.testing.assert_allclose(folds.mean(axis=1), candidates.mean_roc_auc)
        np.testing.assert_allclose(folds.std(axis=1, ddof=0), candidates.std_roc_auc)
        self.assertEqual(winner.feature_names_in_.tolist(), ["age", "polyuria"])
        X = train.drop(columns="target")
        self.assertEqual(winner["preprocess"].transform(X).shape, (50, 3))
        with TemporaryDirectory() as temp:
            path = Path(temp) / "winner.joblib"
            save_winner(winner, X, path)
            np.testing.assert_array_equal(joblib.load(path).predict(X), winner.predict(X))
