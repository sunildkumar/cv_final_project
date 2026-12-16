"""Render the oracle interpolation and residual diagnostic results."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

COLORS = {"forecast": "#136487", "persistence": "#A84928"}
INK, SUBTLE = "#182C3E", "#526370"


def curve(ax, rows, metric, title):
    alpha = [row["alpha"] for row in rows]
    for arm, color in COLORS.items():
        point = [100 * row[arm]["point"][metric] for row in rows]
        lo, hi = 100 * np.asarray([row[arm]["uncertainty"][metric]["ci95"] for row in rows]).T
        ax.fill_between(alpha, lo, hi, color=color, alpha=0.14, linewidth=0)
        ax.plot(alpha, point, color=color, linewidth=2, marker="o", markersize=3)
    ax.set_title(title, loc="left", color=INK, fontweight="bold")
    ax.set_xlabel("True-future blend fraction")
    ax.set_ylabel("Validation score (%)")
    ax.set(xticks=np.arange(0, 1.01, 0.2), xlim=(-0.02, 1.02))


def severity(ax, summary):
    keys = ("total_mse", "projected_mse")
    points = [100 * summary["forecast"][k] / summary["persistence"][k] for k in keys]
    bars = ax.barh(np.arange(2), points, height=0.42, color=COLORS["forecast"], alpha=0.9)
    ax.axvline(100, color=COLORS["persistence"], linestyle="--", linewidth=1.5)
    ax.bar_label(bars, labels=[f"{value:.1f}%" for value in points], padding=5, color=INK)
    ax.text(100, 0.96, "Persistence", ha="center", va="bottom",
            transform=ax.get_xaxis_transform(), color=COLORS["persistence"], fontsize=9)
    ax.set_yticks(range(2), ("Full embedding", "Oracle directions"))
    ax.set(xlim=(0, max(115, 1.18 * max(points))), ylim=(1.6, -0.65))
    ax.set_xlabel("Forecast residual MSE (% of persistence)")
    ax.set_title("Absolute error reduction", loc="left", color=INK, fontweight="bold")


def concentration(ax, runs):
    for index, (seed, run) in enumerate(runs.items()):
        for shift, (arm, color) in zip((-0.13, 0.13), COLORS.items(), strict=True):
            residual = run["residual"][arm]
            lo, hi = 100 * np.asarray(residual["permutation_interval"]["ci95"])
            ax.hlines(index + shift, lo, hi, color=color, linewidth=3.4, alpha=0.34)
            ax.scatter(100 * residual["share"], index + shift, s=27, color=color, zorder=3)
    ax.set_yticks(range(len(runs)), list(runs))
    ax.set_ylim(len(runs) - 0.55, -0.55)
    ax.set_xlabel("Residual energy in the oracle directions (%)")
    ax.set_title("Energy share vs. coordinate permutations", loc="left", color=INK, fontweight="bold")


def render(report, path):
    fig, axs = plt.subplots(2, 2, figsize=(11.1, 8.3))
    fig.patch.set_facecolor("#F7F8F6")
    fig.subplots_adjust(left=0.14, right=0.958, top=0.765, bottom=0.13, wspace=0.37, hspace=0.56)
    for ax in axs.ravel():
        ax.set_facecolor("white")
        ax.set_axisbelow(True)
        ax.grid(color="#E5ECEE")
        ax.tick_params(length=0, labelcolor=INK, labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
    curve(axs[0, 0], report["curves"], "macro_f1", "Window macro-F1")
    curve(axs[0, 1], report["curves"], "failure_recall", "Failure recall")
    severity(axs[1, 0], report["residual"])
    concentration(axs[1, 1], report["runs"])
    fig.text(0.14, 0.944, "BOTTLE FORECASTING  /  DEVELOPMENT VALIDATION", color=COLORS["forecast"],
             fontsize=10, fontweight="bold")
    fig.text(0.14, 0.902, "What the forecast misses", fontsize=28, fontweight="bold", color=INK)
    fig.text(0.14, 0.861,
             f"{report['validation_windows']:,} matched two-second windows  ·  "
             f"{len(report['validation_scenes'])} scenes  ·  {len(report['runs'])} fitted seeds",
             color=SUBTLE, fontsize=11)
    fig.legend(handles=[
        Line2D([], [], color=color, marker="o", markersize=4,
               label="From MLP forecast" if arm == "forecast" else "From copy-current")
        for arm, color in COLORS.items()
    ], loc="lower left", bbox_to_anchor=(0.132, 0.791), ncols=2, frameon=False, labelcolor=INK)
    fig.text(0.14, 0.056, "Curves are equal-seed means with pointwise 95% scene-bootstrap intervals. "
             "Blends use actual future footage.", color=SUBTLE, fontsize=9)
    fig.text(0.14, 0.031, "Residual dots use the F2 linear oracle directions. Pale segments show "
             "the middle 95% of coordinate permutations.", color=SUBTLE, fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=210, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(json.loads(args.results.read_text()), args.output)


if __name__ == "__main__":
    main()
