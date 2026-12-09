"""Render absolute performance and paired confidence intervals for the bottle study."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


def plot(result, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#a6b2c1",
        "axes.labelcolor": "#344458",
        "axes.titlecolor": "#13273b",
        "xtick.color": "#344458",
        "ytick.color": "#344458",
        "text.color": "#13273b",
        "axes.axisbelow": True,
        "figure.facecolor": "#fafbfc",
        "axes.facecolor": "#fafbfc",
        "savefig.facecolor": "#fafbfc",
    })
    styles = {
        "current": ("Current only", "#086b83", "o", "-"),
        "oracle": ("Current + actual future", "#ae421e", "o", "-"),
        "future": ("Actual future only", "#655889", "D", "--"),
    }
    metrics = [
        ("balanced_accuracy", "Balanced accuracy", 0.5),
        ("average_precision", "Average precision", result["test"]["positive_prevalence"]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
    fig.subplots_adjust(left=0.095, right=0.96, bottom=0.15, top=0.74, hspace=0.33, wspace=0.26)
    leads = [r["lead_s"] for r in result["oracle_minus_current"]]
    for j, (metric, name, baseline) in enumerate(metrics):
        upper, lower = axes[:, j]
        for arm, (label, color, marker, style) in styles.items():
            rows = [r for r in result["absolute"] if r["arm"] == arm]
            y = [r[metric] for r in rows]
            lo, hi = np.array([r["ci95"][metric] for r in rows]).T
            upper.fill_between(leads, lo, hi, alpha=0.11, color=color, linewidth=0)
            upper.plot(leads, y, style, marker=marker, color=color, linewidth=2,
                       markersize=5, label=label)
        upper.axhline(baseline, linestyle=":", linewidth=1.4, color="#526170", label="No information")
        upper.set_title(name, loc="left", pad=10, fontweight="bold")
        upper.set_ylim(0, 1.03)
        upper.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        paired = [r[metric] for r in result["oracle_minus_current"]]
        gain = np.array([r["gain"] for r in paired])
        lo, hi = np.array([r["ci95"] for r in paired]).T
        lower.plot(leads, gain * 100, "-o", color=styles["oracle"][1], linewidth=1.9, markersize=5)
        lower.vlines(leads, lo * 100, hi * 100, color=styles["oracle"][1], linewidth=1.6)
        lower.axhline(0, linestyle=":", color="#526170", linewidth=1.4)
        lower.set_title("Gain from adding future", loc="left", pad=10, fontweight="bold")
        lower.set_ylabel("Percentage points")
        lower.set_xticks(leads)
        lower.set_xlabel("Seconds before release")
        primary = leads.index(0.8)
        if j == 0:
            lower.scatter(0.8, gain[primary] * 100, s=85, facecolors="none",
                          edgecolors=styles["oracle"][1], linewidths=1.3, zorder=4)
        for ax in (upper, lower):
            ax.grid(axis="y", color="#dce3eb", linewidth=0.7)
            ax.tick_params(axis="y", length=0)
    test = result["test"]
    fig.text(0.095, 0.951, "Does future video help predict a stable bottle placement?",
             fontsize=19, fontweight="bold")
    fig.text(0.095, 0.91, f"LIBERO Goal 2 · {test['attempts']} held-out attempts in "
             f"{test['scenes']} scenes · Oracle clip ends 2 seconds after the current cutoff",
             fontsize=10.5, color="#344458")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.086, 0.882),
               ncol=4, frameon=False, columnspacing=2.0)
    fig.text(0.095, 0.045, "Shading and vertical bars show 95% scene bootstrap intervals. "
             "The outlined point marks the primary comparison at 0.8 s.",
             fontsize=9, color="#344458")
    for suffix in (".pdf", ".png"):
        fig.savefig(output.with_suffix(suffix), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.results.read_text()), args.output)
