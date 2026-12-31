"""Offline tests. No UCI downloads or real patient records."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.datasets import UCI_IDS, binary_target, training_data
from src.eda import analyze, correlations, outlier_table


def fixture(name):
    """A small stand-in for the dataframes returned by ucimlrepo."""
    x = np.arange(40)
    if name == "heart":
        features = pd.DataFrame({
            "age": x + 30, "trestbps": x + 90, "chol": x + 150,
            "thalach": x + 100, "oldpeak": x / 10, "cp": x % 4, "ca": x % 3,
        })
        features.loc[0, "ca"] = np.nan
        labels = pd.DataFrame({"num": x % 5})
    elif name == "diabetes":
        features = pd.DataFrame({"Age": x + 30, "Sudden weight loss": ["Yes", "No"] * 20})
        labels = pd.DataFrame({"class": ["Positive", "Negative"] * 20})
    else:
        features = pd.DataFrame({"radius1": x / 3, "texture1": x ** 2})
        labels = pd.DataFrame({"Diagnosis": ["B", "M"] * 20})

    def add_duplicate(frame):
        return pd.concat([frame, frame.iloc[:1]], ignore_index=True)

    return SimpleNamespace(data=SimpleNamespace(
        features=add_duplicate(features), targets=add_duplicate(labels)
    ))


class EdaTests(unittest.TestCase):
    def test_targets(self):
        heart = pd.Series([0, 1, 2, 3, 4], name="num")
        self.assertEqual(binary_target("heart", heart).tolist(), [0, 1, 1, 1, 1])
        for name, labels in [("breast_cancer", ["M", "B"]), ("diabetes", ["Positive", "Negative"])]:
            self.assertEqual(binary_target(name, pd.Series(labels)).tolist(), [1, 0])
            with self.assertRaises(ValueError):
                binary_target(name, pd.Series([*labels, None]))
        with self.assertRaises(ValueError):
            binary_target("heart", pd.Series([0, 1, 5], name="num"))

    def test_analysis_keeps_missing_and_extreme_values(self):
        numeric = pd.DataFrame({"age": [30, 31, 32, 33, 34, 90]})
        categories = pd.DataFrame({"symptom": ["No", "No", "Yes", "Yes", None, "No"]})
        target = pd.Series([0, 0, 1, 1, 1, 0], name="target")
        stats, flagged = outlier_table(numeric.assign(second=numeric.age * 2))
        self.assertEqual(stats.loc["age", "flagged"], 1)
        self.assertEqual(flagged.sum(), 1)  # Two flags on one row count once.
        corr = correlations(numeric, categories, target)
        self.assertAlmostEqual(corr.loc["symptom=Yes", "target"], 1)
        self.assertEqual(len(numeric), 6)

    def test_all_reports_and_split_reuse(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name, uci_id in UCI_IDS.items():
                with self.subTest(name=name), patch(
                    "src.datasets.fetch_ucirepo", return_value=fixture(name)
                ) as fetch:
                    train, audit = training_data(name, root)
                    self.assertEqual(audit["duplicates_removed"], 1)
                    self.assertEqual(len(train), 32)
                    test_file = root / name / "test.csv"
                    test = pd.read_csv(test_file)
                    self.assertEqual(len(test), 8)
                    self.assertEqual(set(test["target"]), {0, 1})
                    self.assertTrue(set(train.iloc[:, 0]).isdisjoint(test.iloc[:, 0]))
                    # A rerun must not parse even one row of the synthetic holdout.
                    test_file.write_text("", encoding="utf-8")
                    rerun, _ = training_data(name, root)
                    pd.testing.assert_frame_equal(train, rerun)
                    fetch.assert_called_once_with(id=uci_id)
                    folder = root / "reports" / name
                    summary = analyze(name, train, audit, folder)
                    self.assertIn("32 for training", summary)
                    for file in ("columns.csv", "outliers.csv", "outliers_by_class.csv",
                                 "balance.csv", "balance.png",
                                 "correlations.csv", "correlations.png"):
                        self.assertGreater((folder / file).stat().st_size, 0)
