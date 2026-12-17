"""Plot SYN-R2 saved scores and fitting histories without model inference."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

COLORS = {"direct": "#0072B2", "joint": "#B44A86"}
LABELS = {"direct": "Direct", "joint": "Joint"}


def plot_label_curve(output, results):
    budgets = sorted(map(int, results["budgets"]))
    fig, ax = plt.subplots(figsize=(6.8, 4.3), layout="constrained")
    ax.set(xscale="log", xlabel="Labeled training trajectories", ylabel="Mean test centroid error (px)")
    ax.set_xticks(budgets, [f"{budget:,}" for budget in budgets])
    for model, color in COLORS.items():
        metrics = [results["budgets"][str(budget)][model] for budget in budgets]
        for trial in np.asarray([row["by_seed"] for row in metrics]).T:
            ax.plot(budgets, trial, lw=1, marker=".", color=color, alpha=.25)
        ax.errorbar(budgets, [row["mean"] for row in metrics], yerr=[row["sample_sd"] for row in metrics],
                    marker="o", capsize=4, lw=2, color=color, label=LABELS[model])
    ax.legend(title="Mean ± seed SD", frameon=False)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(output / "label-efficiency.png", dpi=220)
    plt.close(fig)


def plot_histories(output, results):
    budgets = sorted(map(int, results["budgets"]))
    fig, axes = plt.subplots(2, len(budgets), figsize=(11.1, 5.7), layout="constrained")
    for column, budget in enumerate(budgets):
        xy, aux = axes[:, column]
        xy.set(title=f"{budget:,} labeled", yscale="log")
        aux.set(yscale="log", xlabel="Epoch")
        for ax in (xy, aux):
            ax.grid(alpha=.16)
        for model, color in COLORS.items():
            for seed in results["seeds"]:
                path = output / f"{model}-n{budget}-seed{seed}-history.json"
                history = json.loads(path.read_text())
                epochs = [row["epoch"] for row in history]
                epoch = min(history, key=lambda row: row["validation"]["error_px"])["epoch"]
                for split, linestyle in (("train", "--"), ("validation", "-")):
                    xy.plot(epochs, [row[split]["error_px"] for row in history],
                            linestyle=linestyle, color=color, lw=.9, alpha=.55)
                    if model == "joint":
                        aux.plot(epochs, [row[split]["aux_mse"] for row in history],
                                 linestyle=linestyle, color=color, lw=.9, alpha=.55)
                xy.scatter(epoch, history[epoch - 1]["validation"]["error_px"], color=color, s=11)
    axes[0, 0].set_ylabel("Centroid error (px)")
    axes[1, 0].set_ylabel("Future embedding MSE")
    legend = [Line2D([0], [0], color=color, label=LABELS[model]) for model, color in COLORS.items()]
    legend.extend(Line2D([0], [0], color="black", linestyle=style, label=label)
                  for label, style in (("Training", "--"), ("Validation", "-")))
    fig.legend(handles=legend, loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(output / "label-efficiency-fits.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = json.loads((args.output / "results.json").read_text())
    plot_label_curve(args.output, results)
    plot_histories(args.output, results)
