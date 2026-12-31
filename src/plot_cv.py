"""Render the Phase 3 comparison from saved scores without retraining."""

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .datasets import ROOT


def main() -> None:
    folder = ROOT / "reports" / "modeling"
    scores = pd.read_csv(folder / "comparison.csv")
    fig = Figure(figsize=(11, 7.3), facecolor="white")
    ax = fig.add_axes([0.04, 0.04, 0.92, 0.92])
    ax.set(xlim=(0, 10), ylim=(0, 20))
    ax.axis("off")
    ink, teal, muted = "#152e45", "#006951", "#475e72"

    def label(x, y, text, *, size=10, color=ink, bold=False, align="left"):
        ax.text(x, y, text, fontsize=size, color=color, va="center", ha=align,
                weight="bold" if bold else "normal")

    label(0, 19.4, "ROC-AUC across five validation folds", size=19, bold=True)
    label(0, 18.35, "Green cells mark the highest score in each fold. Selection uses the highest mean.",
          size=11, color=muted)
    titles = {"heart": "Heart disease", "diabetes": "Diabetes", "breast_cancer": "Breast cancer"}
    for section, (key, title) in enumerate(titles.items()):
        rows = scores[scores.dataset == key].sort_values("mean_roc_auc", ascending=False)
        top = 16.95 - 5.6 * section
        label(0, top, title, size=13, bold=True)
        for fold in range(1, 6):
            label(2.0 + fold, top, f"Fold {fold}", bold=True, color=muted, align="center")
        label(8.85, top, "Mean ± SD", bold=True, align="center")
        for i, (_, row) in enumerate(rows.iterrows()):
            y = top - (i + 1) * 1.02
            ax.add_patch(Rectangle((0, y - 0.47), 10, 0.94, color="#f2f6fa" if i % 2 == 0 else "#fafbfd"))
            label(0.1, y, row.model, bold=row.selected)
            for fold in range(1, 6):
                col = f"fold_{fold}"
                best = row[col] == rows[col].max()
                if best:
                    ax.add_patch(Rectangle((1.52 + fold, y - 0.46), 0.96, 0.92, color="#c7f1e2"))
                label(2.0 + fold, y, f"{row[col]:.4f}", color=teal if best else muted,
                      bold=best, align="center")
            if row.selected:
                ax.add_patch(Rectangle((7.7, y - 0.46), 2.3, 0.92, color=teal))
            label(8.85, y, f"{row.mean_roc_auc:.4f} ± {row.std_roc_auc:.4f}",
                  color="white" if row.selected else ink, bold=row.selected, align="center")
    label(0, 0.35, "Training data only   •   Best setting per model   •   SD measures fold-to-fold variation",
          color=muted)
    fig.savefig(folder / "comparison.png", dpi=140)


if __name__ == "__main__":
    main()
