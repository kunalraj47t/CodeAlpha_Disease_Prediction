"""Create figures from aggregate Phase 4 reports without reopening the test sets."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

from .datasets import ROOT

REPORTS = ROOT / "reports" / "evaluation"
TITLES = {"heart": "Heart disease", "diabetes": "Diabetes", "breast_cancer": "Breast cancer"}
INK, BLUE, GREEN, RED = "#152e45", "#23669c", "#056550", "#af3e22"


def chart(rows, title, subtitle, height):
    fig = Figure(figsize=(12, height))
    axes = fig.subplots(rows, 3, squeeze=False)
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.68 / height,
                        top=1 - 1.4 / height, wspace=0.35, hspace=0.52)
    fig.text(0.045, 1 - 0.38 / height, title, color=INK, weight="bold", fontsize=17)
    fig.text(0.045, 1 - 0.73 / height, subtitle, color=INK, fontsize=10.5)
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=INK, labelsize=9, length=0, pad=5)
        ax.set_axisbelow(True)
    return fig, axes


def probability_axes(ax):
    ticks = np.arange(0, 1.01, 0.25)
    ax.set(xticks=ticks, yticks=ticks, xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(color="#e1e7ee")
    ax.plot([0, 1], [0, 1], "--", color="#8295aa", lw=1)


def test_plots():
    scores = pd.read_csv(REPORTS / "test_metrics.csv", index_col="dataset")
    curves = pd.read_csv(REPORTS / "roc.csv")
    bins = pd.read_csv(REPORTS / "reliability.csv")
    fig, axes = chart(2, "Held-out results at the training-selected thresholds",
                      "Rows show actual labels and columns show predictions. The orange dot marks the chosen point on each ROC curve.", 8)
    calibration, panels = chart(1, "Probability calibration on the test sets",
                                "Dashed line = perfect agreement. Labels show records per bin. Small bins can vary substantially.", 5)
    for i, (key, title) in enumerate(TITLES.items()):
        m = scores.loc[key]
        ax = axes[0, i]
        ax.set_title(f"{title}   ·   n = {int(m.n)}", color=INK, weight="bold", pad=12)
        ax.set(xlim=(0, 2), ylim=(2, 0), xticks=[0.5, 1.5], yticks=[0.5, 1.5],
               xticklabels=["Predicted −", "Predicted +"], yticklabels=["Actual −", "Actual +"])
        for j, field in enumerate(("tn", "fp", "fn", "tp")):
            y, x = divmod(j, 2)
            correct = x == y
            ax.add_patch(Rectangle((x, y), 1, 1, fc="#daf1eb" if correct else "#fbe9df",
                                   ec="white", lw=3))
            ax.text(x + 0.5, y + 0.46, str(int(m[field])), ha="center", va="center",
                    color=GREEN if correct else RED, fontsize=21, weight="bold")
            ax.text(x + 0.5, y + 0.75, field.upper(), ha="center", va="center", color=INK)

        ax = axes[1, i]
        roc = curves[curves.dataset == key]
        probability_axes(ax)
        ax.plot(roc.fpr, roc.tpr, color=BLUE, lw=2.2)
        ax.scatter(1 - m.specificity, m.recall, s=65, color=RED, zorder=4, clip_on=False)
        ax.set(xlabel="False positive rate", ylabel="Recall" if i == 0 else "")
        ax.set_title(f"ROC-AUC {m.roc_auc:.4f}    ·    Cutoff {m.threshold:.4f}", fontsize=11, color=INK)

        ax = panels[0, i]
        probability_axes(ax)
        subset = bins[bins.dataset == key]
        ax.set_title(f"{title}   ·   Brier {m.brier:.4f}", color=INK, weight="bold", fontsize=11)
        ax.set(xlabel="Mean predicted probability", ylabel="Observed positive rate" if i == 0 else "")
        for row in subset.itertuples():
            point = row.mean_probability, row.positive_fraction
            ax.scatter(*point, color=BLUE, s=40, clip_on=False)
            offset = (-12 if point[0] > 0.90 else 11, -12 if point[1] > 0.9 else 8)
            ax.annotate(str(row.count), point, xytext=offset, textcoords="offset points",
                        ha="center", weight="bold", color=INK, fontsize=9)
    fig.savefig(REPORTS / "confusion_roc.png", dpi=135)
    calibration.savefig(REPORTS / "calibration.png", dpi=135)


def importance_plot():
    data = pd.read_csv(REPORTS / "importance.csv")
    fig, axes = chart(1, "Which inputs did the models rely on?",
                      "Mean increase in Brier score after shuffling one input on training validation folds. Larger bars indicate more reliance.", 5)
    for ax, (key, title) in zip(axes[0], TITLES.items()):
        top = data[data.dataset == key].nlargest(5, "brier_increase")
        ax.set_title(title, color=INK, weight="bold", pad=12)
        ax.set(yticks=[], xticks=[], xlim=(0, data.brier_increase.max() * 1.28), ylim=(4.6, -0.65))
        for y, row in enumerate(top.itertuples()):
            ax.barh(y + 0.14, row.brier_increase, height=0.28, color=GREEN if y == 0 else BLUE)
            ax.text(0, y - 0.16, row.feature, color=INK, va="bottom")
            ax.text(row.brier_increase, y + 0.14, f"  {row.brier_increase:.4f}", va="center", color=INK)
    fig.savefig(REPORTS / "importance.png", dpi=135)


if __name__ == "__main__":
    test_plots()
    importance_plot()
