"""Plot the matched embedding error and clock classification diagnostics."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    report = json.loads(args.results.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    left, right = axes
    cells = report["reconstruction"]["matched"]["lead"]["cells"]
    for arm, style, arm_label in (("mlp", "-", "MLP"), ("persistence", "--", "Persistence")):
        for outcome, color in (("fail", "#a33847"), ("complete", "#156a86")):
            x, y = [], []
            for cell in cells:
                point = cell[outcome][arm]["mean"]
                if cell["included"] and point is not None:
                    x.append(cell["bin"][0])
                    y.append(point)
            left.plot(x, y, linestyle=style, marker="o", color=color, label=f"{arm_label}, {outcome}")
    left.set_xticks(range(4), ["0–0.5", "0.5–1", "1–1.5", "1.5–2"])
    left.set_xlabel("Time from current clip to event (s)")
    left.set_ylabel("Mean standardized embedding error (MSE)")
    left.set_title("Error among preterminal windows")
    left.legend(frameon=False, fontsize=8)

    keys = ("macro_f1", "balanced_accuracy", "failure_precision", "failure_recall")
    x = np.arange(len(keys))
    scores = report["classification"]
    for i, (method, label, color) in enumerate((
        ("constant", "Training majority", "#9b9b9b"),
        ("elapsed", "Elapsed time", "#cf8131"),
        ("current", "Current embedding", "#156a86"),
    )):
        metrics = scores[method]["metrics"]
        point = np.array([metrics[key]["mean"] for key in keys])
        limits = np.array([metrics[key]["ci95"] for key in keys]).T
        offset = x + (i - 1) * 0.25
        right.bar(offset, point * 100, width=0.23, color=color, label=label)
        right.vlines(offset, limits[0] * 100, limits[1] * 100, colors="#333333", linewidth=1)
    right.set_xticks(x, ["Macro-F1", "Balanced\naccuracy", "Failure\nprecision", "Failure\nrecall"])
    right.set_ylabel("Validation score (%)")
    right.set_ylim(0, 100)
    right.set_title("Current embedding and clock baselines")
    right.legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(args.figure, dpi=180)


if __name__ == "__main__":
    main()
