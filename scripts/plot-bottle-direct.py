"""Plot direct Transformer fit histories and scene-bootstrap comparisons."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

METRICS = (("balanced_accuracy", "Balanced accuracy"), ("average_precision", "Average precision"))
STYLES = {
    "direct": ("Direct Transformer", "#0b766e", "o", "-"),
    "current": ("Current only", "#49596d", "s", "--"),
    "transformer-combined": ("Current + Transformer forecast", "#7953a1", "D", "-"),
}
STAGED_STYLES = {
    "finetuned": ("Jointly fine-tuned forecast", "#1456a0", "s", "-"),
    "transformer-combined": STYLES["transformer-combined"],
    "direct": STYLES["direct"],
}


def style(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e1e7ee")
    axis.set_axisbelow(True)


def save(fig, out, name):
    for extension in ("pdf", "png"):
        fig.savefig(out / f"{name}.{extension}", bbox_inches="tight", dpi=200)
    plt.close(fig)


def fit_curves(run, out, staged=False):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True, layout="constrained")
    title = "Staged Transformer fine-tuning" if staged else "Direct Transformer learning curves"
    fig.suptitle(title, fontsize=16, weight="bold")
    for selection_path, ax in zip(sorted(run.glob("lead-*/selection.json")), axes.flat):
        record = json.loads(selection_path.read_text())
        for path, color in zip(sorted(selection_path.parent.glob("lr*-curves.json")), ("#0b766e", "#7953a1")):
            curve = json.loads(path.read_text())
            epochs = [row["epoch"] for row in curve]
            rate = path.name.removeprefix("lr").removesuffix("-curves.json")
            for split, line in (("train", "--"), ("validation", "-")):
                lr_label = "backbone LR" if staged else "LR"
                ax.plot(epochs, [row[f"{split}_bce"] for row in curve], line,
                        label=f"{split.capitalize()}, {lr_label} {rate}", color=color, linewidth=1.75)
        ax.scatter(record["epoch"], record["validation_bce"], facecolor="none",
                   edgecolor="#1d2939", linewidth=1.5, s=85, zorder=5, label="Selected")
        ax.set(title=f"{record['lead_frames'] / 20:g} s before release", xlabel="Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Binary cross-entropy")
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, fontsize=10, loc="center", frameon=False)
    save(fig, out, "staged-fit-curves" if staged else "direct-fit-curves")


def assessment(result, out, staged=False):
    styles = STAGED_STYLES if staged else STYLES
    comparisons = ("transformer-combined", "direct") if staged else ("current", "transformer-combined")
    label_prefix = "Fine-tuned" if staged else "Direct"
    test = result["test"]
    summary = f"LIBERO Goal 2 · {test['attempts']} held-out attempts in {test['scenes']} scenes"
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, layout="constrained")
    fig.suptitle(f"Stable bottle placement classification\n{summary}", fontsize=16, weight="bold")
    for j, (metric, label) in enumerate(METRICS):
        absolute, paired = axes[:, j]
        for arm, (name, color, marker, line) in styles.items():
            rows = [row for row in result["absolute"] if row["arm"] == arm]
            leads = [row["lead_s"] for row in rows]
            low, high = np.asarray([row["ci95"][metric] for row in rows]).T
            absolute.fill_between(leads, low, high, color=color, alpha=0.10, linewidth=0)
            absolute.plot(leads, [row[metric] for row in rows], line, label=name,
                          color=color, marker=marker, markersize=4, linewidth=1.8)
        center = 0.5 if metric == "balanced_accuracy" else test["positive_prevalence"]
        absolute.axhline(center, linestyle=":", color="#8796a6", label="No information")
        absolute.set(title=label, ylim=(0, 1.03))
        absolute.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        for arm, shift in zip(comparisons, (-0.025, 0.025), strict=True):
            name, color, marker, line = styles[arm]
            rows = [row for row in result["differences"] if row["reference"] == arm]
            x = np.asarray([row["lead_s"] for row in rows]) + shift
            gain = 100 * np.asarray([row[metric]["gain"] for row in rows])
            low, high = 100 * np.asarray([row[metric]["ci95"] for row in rows]).T
            paired.vlines(x, low, high, color=color, linewidth=1.2, alpha=0.85)
            paired.plot(x, gain, line, label=f"{label_prefix} minus {name.lower()}",
                        color=color, marker=marker, markersize=4, linewidth=1.8)
        paired.axhline(0, linestyle=":", color="#8796a6")
        paired.set(xticks=leads, xlabel="Seconds before release", ylabel="Gain (percentage points)")
        for ax in (absolute, paired):
            ax.axvspan(0.74, 0.86, color="#8796a6", alpha=0.10, linewidth=0)
            style(ax)
    axes[0, 1].legend(loc="lower left", fontsize=8, frameon=False)
    axes[1, 1].legend(loc="best", fontsize=8, frameon=False)
    save(fig, out, "staged-held-out-comparison" if staged else "direct-held-out-comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--staged", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fit_curves(args.run, args.out, args.staged)
    if args.results is not None:
        assessment(json.loads(args.results.read_text()), args.out, args.staged)


if __name__ == "__main__":
    main()
