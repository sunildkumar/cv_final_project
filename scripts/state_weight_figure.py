"""Render the sealed physical probe comparisons from heldout/report.json."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    r = json.loads(args.report.read_text())
    if (
        r["pairs"] != 3481
        or r["seal"]
        != "7969d53d3910bfdd0359a6c75e5f27ccc2a7ba8b63cc4b2850deb2ab703b1457"
    ):
        raise ValueError("This figure describes the frozen 150-episode test cohort")
    args.out.mkdir(parents=True, exist_ok=True)
    for feature in ("pooled", "grid"):
        fig, axes = plt.subplots(1, 2, figsize=(14, 7.7))
        fig.subplots_adjust(left=0.08, right=0.96, bottom=0.25, top=0.72, wspace=0.25)
        fig.text(
            0.055,
            0.91,
            "Future prediction improved physical state decoding",
            size=26,
            weight="bold",
        )
        fig.text(
            0.055,
            0.842,
            f"HELD-OUT TEST     •     {feature.capitalize()} visual features     •     3.2 s ahead     •     One training seed (2026)",
            size=16,
            color="#43536a",
        )
        x = np.arange(3)
        for i, (method, label, color, marker) in enumerate(
            [
                ("hidden", "Hidden state alone", "#1765a5", "o"),
                ("current_hidden", "Current features + hidden state", "#c35421", "D"),
            ]
        ):
            keys = [f"{arm}/{feature}/{method}" for arm in ("zero", "one", "hundred")]
            y = np.array([r["metrics"][k]["mean"] for k in keys])
            axes[0].plot(x, y, color=color, marker=marker, lw=3, ms=10, label=label)
            for a, b in zip(x, y):
                axes[0].annotate(
                    f"{b:.3f}",
                    (a, b),
                    xytext=(0, 11 if not i else -23),
                    textcoords="offset points",
                    ha="center",
                    color=color,
                    weight="bold",
                    size=15,
                )
            delta = -np.array([r["contrasts"][f"{k} vs {keys[0]}"] for k in keys[1:]])
            np.testing.assert_allclose(delta[:, 0], y[0] - y[1:])
            mid, upper, lower = delta.T
            axes[1].errorbar(
                x[1:] + (i - 0.5) * 0.14,
                mid,
                yerr=[mid - lower, upper - mid],
                color=color,
                fmt=marker + "-",
                lw=2.8,
                ms=10,
                capsize=6,
            )
        axes[0].set(
            xticks=x, xticklabels=["0", "1", "100"], xlim=(-0.3, 2.3), ylim=(2.69, 3.21)
        )
        axes[1].set(
            xticks=[1, 2],
            xticklabels=["1", "100"],
            xlim=(0.62, 2.38),
            ylim=(-0.015, 0.335),
        )
        axes[1].axhline(0, color="#8592a0", lw=1)
        for ax, title in zip(
            axes, ["Mean error (cm) ↓", "Error reduction vs λ = 0 (cm) ↑"]
        ):
            ax.set_title(title, fontsize=19, pad=15)
            ax.set_xlabel("Auxiliary loss weight λ", size=15, labelpad=8)
            ax.tick_params(labelsize=14, length=0, pad=8)
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", color="#e0e6ed")
            ax.set_axisbelow(True)
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc="center",
            bbox_to_anchor=(0.5, 0.144),
            ncol=2,
            frameon=False,
            fontsize=15,
        )
        fig.text(
            0.055,
            0.075,
            "3,481 forecasts across 150 episodes and 30 scenes. Error averages bowl, gripper and drawer distances equally.",
            size=13,
        )
        fig.text(
            0.055,
            0.038,
            "Whiskers show paired 95% scene bootstrap intervals (2,000 draws). They exclude variation across training seeds.",
            size=13,
        )
        for ext in ("png", "pdf"):
            fig.savefig(args.out / f"physical-weight-{feature}.{ext}", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
