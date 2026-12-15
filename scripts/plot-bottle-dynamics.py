"""Render dynamics fit curves and the paired five-lead test comparison."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

METRICS = (("balanced_accuracy", "Balanced accuracy"), ("average_precision", "Average precision"))
STYLES = {
    "current": ("Current only", "#42566a", "o", "--"),
    "oracle": ("Current + actual future", "#a6441c", "s", "-"),
    "future": ("Actual future only", "#a6441c", "s", "-"),
    "mlp-combined": ("Current + MLP forecast", "#087887", "o", "-"),
    "transformer-combined": ("Current + Transformer forecast", "#694997", "D", "-"),
    "mlp-predicted": ("MLP forecast only", "#087887", "o", "-"),
    "transformer-predicted": ("Transformer forecast only", "#694997", "D", "-"),
}


def _format_axis(axis):
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#a6b2c1")
    axis.grid(axis="y", color="#dce3eb", linewidth=0.7)
    axis.set_axisbelow(True)
    axis.tick_params(axis="y", length=0)


def _write(fig, path):
    for suffix in (".pdf", ".png"):
        fig.savefig(path.with_suffix(suffix), dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fit(directories, output):
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True, constrained_layout=True)
    fig.suptitle("Future-feature error during dynamics fitting", fontsize=17, fontweight="bold")
    for path, axis in zip(directories, axes, strict=True):
        sel = json.loads((path / "selection.json").read_text())
        curves = json.loads((path / "curves.json").read_text())
        for (rate, history), color in zip(sorted(curves.items()), ("#087887", "#694997"), strict=True):
            epochs = [row["epoch"] for row in history]
            for split, style in (("validation", "-"), ("train", "--")):
                axis.plot(epochs, [row[split]["mse"] for row in history], style, color=color,
                          linewidth=1.7, label=f"{split.capitalize()}, LR {rate}")
        axis.axhline(sel["validation"]["persistence_mse"], linewidth=1, color="#42566a",
                     linestyle=":", label="Validation persistence")
        axis.scatter(sel["selected_epoch"], sel["validation"]["mse"], s=90, linewidth=1.4,
                     edgecolor="#26374a", facecolor="none", zorder=5, label="Selected")
        axis.set_title({"mlp": "Pooled MLP", "transformer": "Token Transformer"}[sel["family"]], loc="left")
        axis.set_xlabel("Epoch")
        _format_axis(axis)
    axes[0].set_ylabel("Mean squared error per feature")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=9, frameon=False)
    _write(fig, output / "dynamics-fit-curves")


def plot_test(result, output):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.1), sharex=True, constrained_layout=True)
    test = result["test"]
    note = f"LIBERO Goal 2 · {test['attempts']} held-out attempts in {test['scenes']} scenes"
    fig.suptitle(f"Stable placement classification across cutoffs\n{note}", fontsize=16, fontweight="bold")
    panels = (
        ("current", "oracle", "mlp-combined", "transformer-combined"),
        ("current", "future", "mlp-predicted", "transformer-predicted"),
    )
    for i, names in enumerate(panels):
        for j, (metric, label) in enumerate(METRICS):
            axis = axes[i, j]
            for name in names:
                title, color, marker, style = STYLES[name]
                series = [row for row in result["absolute"] if row["arm"] == name]
                leads = [row["lead_s"] for row in series]
                lo, hi = np.array([row["ci95"][metric] for row in series]).T
                axis.fill_between(leads, lo, hi, alpha=0.10, color=color, linewidth=0)
                axis.plot(leads, [row[metric] for row in series], style, color=color, marker=marker,
                          markersize=4, linewidth=1.8, label=title)
            baseline = 0.5 if metric == "balanced_accuracy" else test["positive_prevalence"]
            axis.axhline(baseline, color="#667484", linestyle=":", linewidth=1.25, label="No information")
            axis.set_ylabel(label)
            axis.set_title("Current and future features" if i == 0 else "Future-only diagnostics", loc="left")
            axis.set_xticks(leads)
            axis.set_ylim(0.0, 1.03)
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            _format_axis(axis)
            if i == 1:
                axis.set_xlabel("Seconds before release")
            if j == 0:
                axis.legend(loc="lower left", fontsize=7.5, frameon=False)
    _write(fig, output / "dynamics-test-curves")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1), sharex=True, constrained_layout=True)
    fig.suptitle("Paired gain from adding actual or forecast future features", fontsize=16, fontweight="bold")
    for axis, (metric, label) in zip(axes, METRICS, strict=True):
        for name, shift in zip(panels[0][1:], (-0.025, 0.0, 0.025), strict=True):
            title, color, marker, style = STYLES[name]
            series = [row for row in result["differences"] if row["arm"] == name]
            leads = np.asarray([row["lead_s"] for row in series])
            y = 100 * np.asarray([row[metric]["gain"] for row in series])
            lo, hi = 100 * np.array([row[metric]["ci95"] for row in series]).T
            axis.vlines(leads + shift, lo, hi, color=color, linewidth=1.1, alpha=0.8)
            axis.plot(leads + shift, y, style, color=color, marker=marker, markersize=4,
                      linewidth=1.6, label=title)
        axis.axhline(0, color="#42566a", linestyle=":", linewidth=1.25)
        axis.axvspan(0.75, 0.85, color="#42566a", alpha=0.08, linewidth=0)
        axis.set_xticks(leads)
        axis.set_xlabel("Seconds before release")
        axis.set_ylabel("Percentage points versus current only")
        axis.set_title(label, loc="left")
        _format_axis(axis)
    axes[1].legend(loc="best", fontsize=7.5, frameon=False)
    _write(fig, output / "dynamics-paired-gains")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mlp", type=Path)
    parser.add_argument("transformer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plot_fit((args.mlp, args.transformer), args.output)
    if args.results is not None:
        plot_test(json.loads(args.results.read_text()), args.output)
