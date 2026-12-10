"""Plot CVAE learning curves and the released 0.8-second results."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"1x": "#28618a", "5x": "#a65431"}


def read(path):
    return json.loads(path.read_text())


def learning_curves(small, large, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), layout="constrained")
    panels = (
        ("validation", "energy", "Validation energy", "Normalized feature distance"),
        ("validation", "mean_mse", "Validation prior-mean error", "MSE per feature"),
        ("train", "kl_nats", "Training latent divergence", "KL (nats)"),
        ("validation", "pairwise_distance", "Validation spread at fixed input", "Normalized pairwise distance"),
    )
    for scale, directory in (("1x", small), ("5x", large)):
        selection = read(directory / "selection.json")
        curves = read(directory / "curves.json")
        best_beta, best_ep = selection["selected_beta"], selection["selected_epoch"]
        for beta, rows in sorted(curves.items(), key=lambda item: float(item[0])):
            for ax, (split, metric, title, units) in zip(axes.flat, panels, strict=True):
                series = [(r["epoch"], r[split][metric]) for r in rows if metric in r[split]]
                x, y = zip(*series, strict=True)
                ax.plot(x, y, color=COLORS[scale], linestyle="-" if float(beta) == .001 else "--",
                        label=f"{scale}, β={float(beta):g}")
                if float(beta) == best_beta and metric in rows[best_ep][split]:
                    ax.scatter(best_ep, rows[best_ep][split][metric], color=COLORS[scale], marker="o", s=24)
                ax.set(title=title, xlabel="Epoch", ylabel=units)
                ax.grid(axis="y", alpha=.18)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(output / "cvae-learning-curves.png", dpi=180)
    plt.close(fig)


def matched_curves(directory, output):
    curves = read(directory / "curves.json")
    if not any("matched" in row for rows in curves.values() for row in rows):
        return
    chosen = read(directory / "selection.json")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), layout="constrained")
    panels = (
        ("loss", "Posterior objective", "Weighted objective"),
        ("prior_energy", "Prior forecast energy", "Normalized feature distance"),
        ("posterior_mse", "Posterior reconstruction", "MSE per feature"),
        ("kl_nats", "Posterior-to-prior divergence", "KL (nats)"),
    )
    for beta, rows in sorted(curves.items(), key=lambda item: float(item[0])):
        for split, color in (("train", COLORS["1x"]), ("validation", COLORS["5x"])):
            for ax, (metric, title, units) in zip(axes.flat, panels, strict=True):
                x = [row["epoch"] for row in rows]
                y = [row["matched"][split][metric] for row in rows]
                ax.plot(x, y, color=color, linestyle="-" if float(beta) == .001 else "--",
                        label=f"{split.title()}, β={float(beta):g}")
                if float(beta) == chosen["selected_beta"]:
                    epoch = chosen["selected_epoch"]
                    ax.scatter(epoch, y[epoch], color=color, s=20)
                ax.set(title=title, xlabel="Epoch", ylabel=units)
                ax.grid(axis="y", alpha=.18)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("700-scene fit · matched post-epoch diagnostics")
    fig.savefig(output / "cvae-matched-training-validation.png", dpi=180)
    plt.close(fig)


def assessment(data, output):
    lead = 16
    methods = ("transformer", "cvae-mean", "cvae-probability")
    labels = ("Transformer", "CVAE mean feature", "CVAE mean probability")
    rows = {r["arm"]: r for r in data["absolute"] if r["lead_frames"] == lead}
    projected = {(r["scale"], r["readout"]): r for r in data["decision_projection"] if r["lead_frames"] == lead}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained")
    for ax, metric, title in zip(axes[:2], ("balanced_accuracy", "average_precision"),
                                ("Balanced accuracy", "Average precision"), strict=True):
        for k, (scale, color) in enumerate(COLORS.items()):
            for j, method in enumerate(methods):
                row = rows[f"{scale}/original-oracle-{method}"]
                point, (low, high) = row[metric], row["ci95"][metric]
                y = j + (k - .5) * .28
                ax.hlines(y, low, high, color=color, linewidth=1.5)
                ax.scatter(point, y, color=color, label=scale if j == 0 else None)
        ax.set(title=title, xlabel="Original oracle", yticks=range(len(labels)), yticklabels=labels)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.18)
    axes[0].legend(fontsize=8)
    nominal = np.array([50, 80, 90])
    for scale, color in COLORS.items():
        row = projected[scale, "original"]
        axes[2].plot(nominal, [100 * row[f"coverage_{q}"] for q in nominal], color=color, marker="o")
    axes[2].plot([45, 95], [45, 95], color="#555555", linestyle=":")
    axes[2].set(xlabel="Nominal coverage (%)", ylabel="Observed coverage (%)",
                title="Future logit projection", xticks=nominal, ylim=(0, 100), xlim=(45, 95))
    axes[2].grid(axis="y", alpha=.18)
    fig.suptitle("Bottle placement assessment · 0.8 seconds before release")
    fig.savefig(output / "cvae-assessment.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("small", "large", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    learning_curves(args.small, args.large, args.output)
    matched_curves(args.large, args.output)
    if args.results is not None:
        assessment(read(args.results), args.output)


if __name__ == "__main__":
    main()
