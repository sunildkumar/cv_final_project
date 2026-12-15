"""Plot scaling fit curves and matched fresh assessment estimates."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

METHODS = {
    "current": "Current only", "oracle": "Current + actual future",
    "mlp-combined": "Current + MLP forecast",
    "transformer-combined": "Current + Transformer forecast",
    "direct": "Direct Transformer", "staged": "Fine-tuned Transformer",
    "original-oracle-transformer": "Transformer, fixed oracle",
}
METRICS = {"balanced_accuracy": "Balanced accuracy", "average_precision": "Average precision"}
COLORS = ("#35659a", "#b2512d")


def save(fig, output, name):
    for ext in ("pdf", "png"):
        fig.savefig(output / f"{name}.{ext}", bbox_inches="tight", dpi=180)
    plt.close(fig)


def dynamics_fit(roots, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharey=True, layout="constrained")
    fig.suptitle("Pooled future feature prediction on development scenes", weight="bold")
    for i, family in enumerate(("mlp", "transformer")):
        for j, root in enumerate(roots):
            ax = axes[i, j]
            directory = root / family
            curves = json.loads((directory / "curves.json").read_text())
            selected = json.loads((directory / "selection.json").read_text())
            for (rate, curve), color in zip(curves.items(), COLORS, strict=True):
                for split, style in (("train", "--"), ("validation", "-")):
                    ax.plot([r["epoch"] for r in curve], [r[split]["mse"] for r in curve],
                            style, color=color, label=f"{split.capitalize()}, LR {rate}")
            ax.axhline(curve[0]["validation"]["persistence_mse"], color="#64748b", linestyle=":",
                       label="Validation identity control")
            ax.scatter(selected["selected_epoch"], selected["validation"]["mse"],
                       facecolors="none", edgecolors="#0f172a", s=95, zorder=6, label="Selected")
            ax.set(title=f"{'MLP' if family == 'mlp' else 'Transformer'} · {(140, 700)[j]} train scenes",
                   xlabel="Epoch", ylabel="Feature MSE" if j == 0 else None)
            ax.grid(axis="y", alpha=.22)
            ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    save(fig, output, "dense-fit-curves")


def assessment(results, output):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    count = results["test"]
    fig.suptitle(f"Scaling at 0.8 s before release · {count['attempts']} eligible attempts, "
                 f"{count['scenes']} new scenes", weight="bold")
    pairs = {row["method"].split("/", 1)[1]: row for row in results["paired"]
             if row["contrast"] == "5x_minus_1x" and row["lead_frames"] == 16}
    y = np.arange(len(METHODS))
    for ax, (metric, label) in zip(axes, METRICS.items(), strict=True):
        for k, method in enumerate(METHODS):
            row = pairs[method][metric]
            low, high = np.asarray(row["ci95"]) * 100
            ax.hlines(k, low, high, color=COLORS[0], lw=2)
            ax.scatter(row["delta"] * 100, k, s=28, color=COLORS[0])
        ax.set(yticks=y, yticklabels=list(METHODS.values()), xlabel="700 minus 140 scenes (pp)",
               title=label)
        ax.invert_yaxis()
        ax.axvline(0, color="#64748b", linestyle=":")
        ax.grid(axis="x", alpha=.22)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    save(fig, output, "paired-scale-at-primary-lead")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, (metric, title) in zip(axes, METRICS.items(), strict=True):
        for method, marker in (("current", "s"), ("oracle", "^"), ("transformer-combined", "o"),
                               ("direct", "D"), ("staged", "P")):
            for scale, color in zip(("1x", "5x"), COLORS, strict=True):
                rows = sorted((row for row in results["absolute"] if row["arm"] == f"{scale}/{method}"),
                              key=lambda r: r["lead_s"])
                ax.plot([r["lead_s"] for r in rows], [r[metric] for r in rows],
                        marker=marker, color=color, ls="-" if scale == "5x" else "--",
                        label=f"{METHODS[method]} · {scale}")
        ax.set(xlabel="Seconds before release", title=title,
               xticks=(.2, .4, .8, 1.6, 2), ylim=(0, 1.01))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.axvline(.8, color="#64748b", linestyle=":", alpha=.5)
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, fontsize=9)
    save(fig, output, "assessment-by-lead")


def projection_plot(results, output):
    rows = [r for r in results["projections"] if r["readout"] == "original"
            and r["head"] == "oracle" and r["lead_frames"] == 16]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    fig.suptitle("Frozen original oracle at 0.8 s before release", weight="bold")
    methods = {"identity": "Identity forecast", "mlp": "MLP forecast", "transformer": "Transformer forecast"}
    error, gap = axes
    for j, (scale, color) in enumerate(zip(("1x", "5x"), COLORS, strict=True)):
        selected = {r["method"]: r for r in rows if r["scale"] == scale}
        shift = (-.1, .1)[j]
        for i, method in enumerate(methods):
            row = selected[method]
            error.scatter(row["projected_mse_ratio_vs_identity"], i + shift, color=color,
                          label=f"{scale} train scenes" if i == 0 else None)
            gap.hlines(i + shift, *row["future_gap_ci95"], color=color, lw=2)
            gap.scatter(row["future_gap"], i + shift, color=color)
        if j == 0:
            gap.axvline(selected["actual"]["future_gap"], color="#64748b", linestyle=":",
                        label="Actual-future gap")
    for ax, xlabel in zip(axes, ("Direction MSE / identity MSE", "Stable − unstable future logits"), strict=True):
        ax.set(yticks=np.arange(len(methods)), yticklabels=list(methods.values()), xlabel=xlabel)
        ax.invert_yaxis()
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=.22)
        ax.legend(loc="best", frameon=False)
    save(fig, output, "fixed-oracle-direction")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("historical_fit", type=Path)
    parser.add_argument("scaled_fit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    dynamics_fit((args.historical_fit, args.scaled_fit), args.output)
    if args.results:
        result = json.loads(args.results.read_text())
        assessment(result, args.output)
        projection_plot(result, args.output)


if __name__ == "__main__":
    main()
