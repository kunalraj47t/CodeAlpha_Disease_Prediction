"""Exercise the actual Streamlit forms using only fictional examples."""

import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from app.inference import ROOT, load_bundle, predict
from app.inputs import EXAMPLES, LABELS


class AppTests(unittest.TestCase):
    def test_forms_match_saved_probabilities(self):
        ui = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
        edits = {"heart": ("cp", 4), "diabetes": ("polydipsia", "Yes"),
                 "breast_cancer": ("texture3", 34.2)}
        for name, (field, edit) in edits.items():
            with self.subTest(name=name):
                ui.segmented_control[0].set_value(name).run()
                self.assertFalse(ui.exception or ui.error)
                self.assertEqual(len(ui.number_input) + len(ui.selectbox) + len(ui.checkbox),
                                 len(EXAMPLES[name]))
                # Streamlit enumerates widgets by column, not by visual row.
                widgets = [*ui.checkbox, *ui.selectbox, *ui.number_input]
                widget = next(item for item in widgets if item.label == LABELS[field])
                widget.set_value(True if name == "diabetes" else edit)
                ui.button(key=f"submit_{name}").click().run()
                self.assertFalse(ui.exception or ui.error)
                html = " ".join(element.body for element in ui.html)
                self.assertIn("does not provide a medical diagnosis", html)
                self.assertIn("Submitted inputs", html)
                self.assertIn("Top model inputs", html)
                bundle = load_bundle(name)
                example = EXAMPLES[name] | {field: edit}
                frame = pd.DataFrame([example], columns=bundle["features"])
                probability = bundle["model"].predict_proba(frame)[0, 1]
                threshold = bundle["threshold"]
                if name == "heart":
                    self.assertTrue(threshold < probability < 0.5)
                self.assertIn(f">{probability:.2%}</div>", html)
                self.assertIn(f"Threshold {threshold:.2%}", html)
                self.assertIn("At or above threshold" if probability >= threshold
                              else "Below threshold", html)
                ui.button(key=f"reset_{name}").click().run()
                initial = predict(bundle, EXAMPLES[name])[0]
                self.assertIn(f">{initial:.2%}</div>", " ".join(e.body for e in ui.html))

    def test_validation_and_boundary(self):
        bundle = load_bundle("heart")
        values = EXAMPLES["heart"]
        for change in ({"age": None}, {"oldpeak": np.nan}, {"cp": 9}, {"target": 1}):
            with self.assertRaises(ValueError):
                predict(bundle, values | change)
        model = Mock()
        cutoff = bundle["threshold"]
        model.predict_proba.return_value = np.array([[1 - cutoff, cutoff]])
        _, positive, outside = predict(bundle | {"model": model}, values | {"age": 80})
        self.assertTrue(positive)
        self.assertEqual(outside, ["Age (years)"])

    def test_out_of_range_warning(self):
        ui = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
        ui.number_input[0].set_value(80)
        ui.button(key="submit_heart").click().run()
        self.assertFalse(ui.exception)
        self.assertIn("Outside the training range", ui.warning[0].value)
