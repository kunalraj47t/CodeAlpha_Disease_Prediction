"""Synthetic checks for calibration, cutoff selection and final metrics."""

import unittest

import numpy as np
import pandas as pd
from sklearn.svm import SVC

from src.calibrate import select_threshold, training_predictions
from src.evaluate import evaluate_scores


class EvaluationTests(unittest.TestCase):
    def test_recall_floor_and_precision(self):
        y = np.array([1, 1, 1, 0, 0])
        p = np.array([0.9, 0.6, 0.3, 0.4, 0.1])
        best = select_threshold(y, p)
        self.assertEqual(best["threshold"], 0.3)
        self.assertEqual(best["recall"], 1.0)
        self.assertEqual(best["precision"], 0.75)
        # If recall at 0.5 is already perfect, don't sacrifice it for precision.
        best = select_threshold(y, np.array([0.9, 0.8, 0.5, 0.7, 0.1]), target=0.6)
        self.assertEqual(best["threshold"], 0.5)

    def test_threshold_applies_inclusively_and_auc_uses_scores(self):
        y = np.array([0, 1, 0, 1, 1])
        p = np.array([0.0, 0.25, 0.6, 0.8, 1.0])
        m, curve, bins = evaluate_scores(y, p, 0.25)
        self.assertEqual([m[k] for k in ("tn", "fp", "fn", "tp")], [1, 1, 0, 3])
        self.assertEqual(m["fn_at_0.5"], 1)
        self.assertAlmostEqual(m["roc_auc"], 5 / 6)
        self.assertAlmostEqual(np.trapezoid(curve.tpr, curve.fpr), m["roc_auc"])
        self.assertEqual(bins["count"].sum(), len(y))

    def test_unfitted_svm_gets_out_of_fold_probabilities(self):
        X = pd.DataFrame({"x": np.arange(60), "z": np.tile([0, 1, 2], 20)})
        y = pd.Series([0, 1] * 30)
        svm = SVC()
        scores, raw, ranks = training_predictions(svm, X, y, repeats=2)
        self.assertFalse(hasattr(svm, "support_"))
        self.assertTrue(((scores >= 0) & (scores <= 1)).all())
        self.assertTrue(np.isnan(raw).all())
        self.assertEqual(set(ranks.feature), set(X.columns))
