"""Exercise the preprocessing branches with small, offline examples."""

import unittest

import numpy as np
import pandas as pd

from src.check_preprocessing import check_dataset
from src.preprocessing import build_preprocessor


class PreprocessingTests(unittest.TestCase):
    def test_numeric_imputation_and_scaling_use_only_fit_rows(self):
        fit = pd.DataFrame({"radius1": [1.0, 3.0, np.nan], "area1": [4, 4, 4]})
        validation = pd.DataFrame({"radius1": [np.nan, 102.0], "area1": [4, 4]}, index=[7, 2])
        for scale in (False, True):
            prep = build_preprocessor("breast_cancer", fit, scale_numeric=scale)
            self.assertNotIn("categorical", prep.fit(fit).named_transformers_)
            output = prep.transform(validation)
            self.assertTrue(output.index.equals(validation.index))
            # The median is 2. After filling, the fitting values are 1, 3 and 2.
            expected = [0, 100 / np.std([1, 3, 2])] if scale else [2, 102]
            np.testing.assert_allclose(output["numeric__radius1"], expected)
            np.testing.assert_allclose(output["numeric__area1"], 0 if scale else 4)

    def test_heart_category_seen_only_in_validation(self):
        fit = pd.DataFrame({
            "age": [51, 52, 53], "trestbps": [120, 135, 130], "chol": [180, 190, 200],
            "thalach": [140, 141, 142], "oldpeak": [0, 1, 2], "restecg": [0, 0, 2],
        })
        prep = build_preprocessor("heart", fit, scale_numeric=True)
        fitted = prep.fit_transform(fit)
        validation = fit.iloc[:2].assign(restecg=[1, np.nan])
        output = prep.transform(validation)
        self.assertTrue(output.columns.equals(fitted.columns))
        # Unknown code 1 gets all zeros. Missing ECG gets the most frequent code 0.
        np.testing.assert_array_equal(output.filter(like="restecg"), [[0, 0], [1, 0]])

    def test_diabetes_missing_answers_and_validation_coverage(self):
        frame = pd.DataFrame({
            "age": np.arange(20, 40), "polyuria": ["Yes", "No", "Yes", np.nan] * 5,
            "target": [0, 1] * 10,
        })
        report = check_dataset("diabetes", frame)
        for variant in ("scaled", "unscaled"):
            rows = report[report.variant == variant]
            self.assertEqual(rows.fold.tolist(), [1, 2, 3, 4, 5])
            self.assertEqual(rows.validation_rows.sum(), len(frame))
            self.assertEqual(rows.missing_validation.sum(), 5)
            self.assertTrue((rows.output_features == 3).all())
            self.assertEqual(rows.nonfinite_output.sum(), 0)

    def test_reject_target_and_id(self):
        for column in ("target", "id"):
            with self.assertRaises(ValueError):
                build_preprocessor("breast_cancer", pd.DataFrame({column: [0, 1]}),
                                   scale_numeric=False)
