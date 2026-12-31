"""Export the Phase 4 parameters to the static Vercel demo, without training."""

import json

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from app.inference import RANGES, ROOT, load_bundle
from app.inputs import CHOICES, EXAMPLES, LABELS, TITLES


def export_model(name):
    bundle = load_bundle(name)
    calibrated, = bundle["model"].calibrated_classifiers_
    sigmoid, = calibrated.calibrators_
    pipeline = calibrated.estimator
    branches = pipeline["preprocess"].named_transformers_
    numeric = branches["numeric"]
    classifier = pipeline["model"]
    fields = list(numeric.feature_names_in_)
    categories = {}
    if "categorical" in branches:
        cat = branches["categorical"]
        for key, levels in zip(cat.feature_names_in_, cat["encode"].categories_, strict=True):
            categories[key] = levels.tolist()
            assert set(categories[key]) == set(CHOICES[key])

    if isinstance(classifier, LogisticRegression):
        params = {"weights": classifier.coef_[0].tolist()}
    elif isinstance(classifier, SVC) and classifier.kernel == "rbf":
        params = {"support": classifier.support_vectors_.tolist(),
                  "weights": classifier.dual_coef_[0].tolist(), "gamma": classifier._gamma}
    else:
        raise ValueError("Revisit the browser scorer for this classifier.")

    ranking = pd.read_csv(ROOT / "reports/evaluation/importance.csv")
    top = ranking[ranking.dataset == name].nlargest(3, "brier_increase")
    return {
        "title": TITLES[name], "example": EXAMPLES[name], "ranges": RANGES[name],
        "labels": {k: LABELS[k] for k in bundle["features"]},
        "options": {k: CHOICES[k] for k in categories}, "categories": categories,
        "numeric": fields, "means": numeric["scale"].mean_.tolist(),
        "scales": numeric["scale"].scale_.tolist(), "intercept": classifier.intercept_[0],
        "sigmoid": [sigmoid.a_, sigmoid.b_], "threshold": bundle["threshold"],
        "importance": dict(zip(top.feature, top.brier_increase)), **params,
    }


if __name__ == "__main__":
    output = ROOT / "web" / "models.json"
    output.write_text(json.dumps({k: export_model(k) for k in TITLES}, allow_nan=False),
                      encoding="utf-8")
    print("Exported", output)
