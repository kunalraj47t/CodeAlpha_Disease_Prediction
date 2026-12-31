"""Run from the project root with python -m src.eda."""

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from .datasets import ROOT, UCI_IDS, numeric_columns, training_data

REPORTS = ROOT / "reports" / "eda"
TITLES = {
    "heart": "Heart disease",
    "diabetes": "Early stage diabetes",
    "breast_cancer": "Breast cancer (malignancy)",
}


def outlier_table(measurements: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Flag extreme observations with Tukey's fences. Keep all training rows."""
    stats = measurements.describe().T
    iqr = stats["75%"] - stats["25%"]
    stats["lower_fence"] = stats["25%"] - 1.5 * iqr
    stats["upper_fence"] = stats["75%"] + 1.5 * iqr
    flags = measurements.lt(stats["lower_fence"]) | measurements.gt(stats["upper_fence"])
    stats["flagged"] = flags.sum()
    stats["flagged_pct"] = 100 * stats["flagged"] / stats["count"].replace(0, np.nan)
    # A row can have several extreme measurements. Count each record only once.
    return stats.sort_values("flagged", ascending=False), flags.any(axis=1)


def correlations(measurements: pd.DataFrame, categories: pd.DataFrame,
                 target: pd.Series) -> pd.DataFrame:
    """Build temporary indicators for descriptive analysis only."""
    parts = [measurements]
    for column, values in categories.items():
        # For binary columns, one indicator fully describes the other.
        indicators = pd.get_dummies(
            values, prefix=column, prefix_sep="=", drop_first=values.nunique() == 2,
            dtype=float,
        )
        # An absent response is unknown, not a negative response.
        indicators.loc[values.isna(), :] = np.nan
        parts.append(indicators)
    return pd.concat([*parts, target], axis=1).corr(method="pearson")


def plot_report(title: str, counts: pd.Series, corr: pd.DataFrame, folder: Path) -> None:
    """Save plots without requiring a GUI or an active notebook."""
    sns.set_theme(style="white", font_scale=0.95)
    colors = ["#276191", "#ba5036"]
    fig = Figure(figsize=(6, 3.4), layout="constrained")
    ax = fig.subplots()
    bars = ax.barh(["0   Negative", "1   Positive"], counts, color=colors, height=0.54)
    ax.bar_label(bars, labels=[f"{n}   ({n / counts.sum():.1%})" for n in counts], padding=6)
    ax.set(xlim=(0, counts.max() * 1.47), xlabel="Training records")
    ax.set_title(f"{title}  |  Class balance", loc="left", weight="bold", pad=12)
    sns.despine(ax=ax, left=True)
    fig.savefig(folder / "balance.png", dpi=150)

    size = max(8, len(corr) * 0.40)
    fig = Figure(figsize=(size + 2, size + 1), layout="constrained")
    ax = fig.subplots()
    sns.heatmap(
        corr, mask=np.triu(np.ones(corr.shape, dtype=bool), k=1), ax=ax,
        cmap=sns.diverging_palette(245, 20, as_cmap=True), vmin=-1, vmax=1, center=0,
        square=True, linewidths=0.3, xticklabels=True, yticklabels=True,
        cbar_kws={"label": "Pearson correlation", "shrink": 0.65},
    )
    ax.tick_params(axis="x", labelrotation=90)
    ax.tick_params(axis="y", labelrotation=0)
    ax.set_title(f"{title}  |  Training correlations", loc="left", weight="bold", pad=15)
    fig.savefig(folder / "correlations.png", dpi=150)


def top_values(series: pd.Series, limit: int = 3) -> str:
    """Preserve signs when ranking associations by magnitude."""
    ranked = series.dropna().sort_values(key=abs, ascending=False).head(limit)
    return ", ".join(f"{key} ({value:+.3f})" for key, value in ranked.items()) or "undefined"


def analyze(name: str, train: pd.DataFrame, audit: dict, folder: Path) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    target = train["target"]
    features = train.drop(columns="target")
    numeric = numeric_columns(name, features)
    measurements = features[numeric].apply(pd.to_numeric, errors="raise")
    categories = features.drop(columns=numeric)

    profile = pd.DataFrame({
        "dtype": train.dtypes.astype(str),
        "role": ["target" if c == "target" else "measurement" if c in numeric
                 else "category" for c in train],
        "distinct_observed": train.nunique(),
        "missing": train.isna().sum(),
        "missing_pct": train.isna().mean() * 100,
    })
    profile.to_csv(folder / "columns.csv", index_label="column")
    counts = target.value_counts().reindex([0, 1], fill_value=0)
    balance = pd.DataFrame({"count": counts, "percent": 100 * counts / len(train)})
    balance.to_csv(folder / "balance.csv", index_label="target")
    outliers, row_flags = outlier_table(measurements)
    outliers.to_csv(folder / "outliers.csv", index_label="feature")
    by_class = row_flags.groupby(target).agg(["size", "sum"])
    by_class.columns = ["rows", "flagged_rows"]
    by_class["flagged_pct"] = 100 * by_class["flagged_rows"] / by_class["rows"]
    by_class.to_csv(folder / "outliers_by_class.csv", index_label="target")
    corr = correlations(measurements, categories, target)
    corr.to_csv(folder / "correlations.csv", index_label="variable")
    plot_report(TITLES[name], counts, corr, folder)

    missing = profile.loc[profile["missing"] > 0, "missing"]
    flagged = outliers.loc[outliers["flagged"] > 0, "flagged"].head(3)
    # With exact duplicates removed, repeated profiles have different labels.
    conflicts = features.duplicated(keep=False).sum()
    associations = corr["target"].drop("target")
    pairs = measurements.corr()
    upper = pairs.where(np.triu(np.ones(pairs.shape, dtype=bool), k=1)).stack()
    strong = upper[upper.abs() >= 0.90]
    strong.index = [f"{a} / {b}" for a, b in strong.index]
    return "\n".join([
        f"{TITLES[name]} (UCI {audit['uci_id']})",
        f"  {audit['source_rows']} source rows, {audit['duplicates_removed']} exact duplicates "
        f"removed, {len(train)} for training, {audit['test_rows']} reserved for testing.",
        f"  Training features — {len(numeric)} measurements, {len(categories.columns)} categories.",
        f"  Storage types — {features.dtypes.astype(str).value_counts().to_dict()}",
        f"  Missing entries by column — {missing.to_dict() or 'none'}",
        f"  Training rows with matching features and conflicting labels — {conflicts}",
        f"  Class 0 — {counts[0]} ({counts[0] / len(train):.1%}). "
        f"Class 1 — {counts[1]} ({counts[1] / len(train):.1%}).",
        f"  Most IQR flags by measurement (up to 3) — {flagged.to_dict() or 'none'}",
        f"  Rows with any IQR flag — {row_flags.sum()} total. "
        f"Class 0 — {by_class.at[0, 'flagged_rows']} ({by_class.at[0, 'flagged_pct']:.1f}%). "
        f"Class 1 — {by_class.at[1, 'flagged_rows']} ({by_class.at[1, 'flagged_pct']:.1f}%).",
        f"  Largest absolute correlations with class 1 — {top_values(associations)}",
        f"  Measurement pairs with |r| >= 0.90 — {len(strong)}"
        + (f". Examples — {top_values(strong)}" if len(strong) else ""),
    ])


def main() -> None:
    summaries = []
    for name in UCI_IDS:
        print(f"Preparing {TITLES[name]}...", flush=True)
        train, audit = training_data(name)
        summaries.append(analyze(name, train, audit, REPORTS / name))
    summary = "\n\n".join([
        "EDA | Only duplicate and split counts refer to the full input. "
        "All other statistics use training data.",
        *summaries,
        "IQR flags are for review only. Correlations describe associations, "
        "not causes or model importance. Educational use only.",
    ])
    (REPORTS / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
