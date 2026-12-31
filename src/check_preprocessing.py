"""Run training-only preprocessing checks with python -m src.check_preprocessing."""

import numpy as np
import pandas as pd

from .datasets import ROOT, UCI_IDS, training_data
from .preprocessing import build_preprocessor, training_folds

REPORTS = ROOT / "reports" / "preprocessing"


def check_dataset(name: str, train: pd.DataFrame) -> pd.DataFrame:
    """Fit each variant independently in each fold. Keep only aggregate results."""
    X = train.drop(columns="target")
    y = train["target"]
    if set(y.unique()) != {0, 1} or y.value_counts().min() < training_folds().n_splits:
        raise ValueError(f"{name}: need both binary classes with at least five rows each.")

    results = []
    for fold, (fit_idx, val_idx) in enumerate(training_folds().split(X, y), start=1):
        fit = X.iloc[fit_idx]
        validation = X.iloc[val_idx]
        if fit.isna().all().any():
            raise ValueError(f"{name} fold {fold}: a feature has no observed fitting values.")

        for scale in (True, False):
            # No validation rows contribute to medians, modes, vocabulary or scaling.
            prep = build_preprocessor(name, fit, scale_numeric=scale)
            fitted = prep.fit_transform(fit)
            validated = prep.transform(validation)
            if not fitted.columns.equals(validated.columns) or not fitted.columns.is_unique:
                raise ValueError(f"{name} fold {fold}: inconsistent transformed columns.")
            if not fitted.index.equals(fit.index) or not validated.index.equals(validation.index):
                raise ValueError(f"{name} fold {fold}: changed row order.")
            nonfinite = sum(np.count_nonzero(~np.isfinite(frame.to_numpy()))
                            for frame in (fitted, validated))
            if nonfinite:
                raise ValueError(f"{name} fold {fold}: found {nonfinite} nonfinite values.")

            # Independently reconstruct the expected numeric validation values
            # using only the fitting rows. The validation mean need not be zero.
            numeric = prep.named_transformers_["numeric"]
            cols = numeric.feature_names_in_
            medians = fit[cols].median()
            np.testing.assert_allclose(numeric["impute"].statistics_, medians)
            expected = validation[cols].fillna(medians)
            if scale:
                filled = fit[cols].fillna(medians)
                spread = filled.std(ddof=0).replace(0, 1)
                expected = (expected - filled.mean()) / spread
            np.testing.assert_allclose(validated.iloc[:, :len(cols)], expected, atol=1e-10)

            unseen = 0
            if "categorical" in prep.named_transformers_:
                cat = prep.named_transformers_["categorical"]
                for col, mode, levels in zip(
                    cat.feature_names_in_, cat["impute"].statistics_, cat["encode"].categories_
                ):
                    if mode not in fit[col].mode().values or set(levels) != set(fit[col].dropna()):
                        raise ValueError(f"{name} fold {fold}: unexpected mode or levels for {col}.")
                    unseen += (~validation[col].dropna().isin(levels)).sum()

            results.append({
                "dataset": name, "variant": "scaled" if scale else "unscaled", "fold": fold,
                "fit_rows": len(fit), "validation_rows": len(validation),
                "input_features": X.shape[1], "output_features": fitted.shape[1],
                "missing_fit": fit.isna().sum().sum(),
                "missing_validation": validation.isna().sum().sum(),
                "unseen_validation": unseen,
                "nonfinite_output": nonfinite,
            })
    return pd.DataFrame(results)


def main() -> None:
    reports = []
    for name in UCI_IDS:
        train, _ = training_data(name)
        reports.append(check_dataset(name, train))
    results = pd.concat(reports, ignore_index=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORTS / "folds.csv", index=False)
    summary = results.groupby(["dataset", "variant"], sort=False).agg(
        folds=("fold", "size"),
        validation_rows=("validation_rows", "sum"),
        inputs=("input_features", "first"),
        min_outputs=("output_features", "min"),
        max_outputs=("output_features", "max"),
        missing_before=("missing_validation", "sum"),
        unseen=("unseen_validation", "sum"),
        nonfinite_after=("nonfinite_output", "sum"),
    )
    summary.to_csv(REPORTS / "summary.csv")
    print(summary.to_string())
    print("All checks passed. Only aggregate reports were saved.")


if __name__ == "__main__":
    main()
