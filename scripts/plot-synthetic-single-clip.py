"""Plot SYN-R1 learning curves and zoomed examples from its saved artifacts."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np


STYLES = {
    "persistence": ("Persistence", "#E69F00", "x", 85),
    "resnet18": ("ResNet18", "#0072B2", "o", 125),
    "direct": ("Direct MLP", "#009E73", "s", 180),
    "joint": ("Joint MLP", "#CC79A7", "^", 225),
}


def plot_curves(output):
    fig, (xy, aux) = plt.subplots(1, 2, figsize=(8, 3.6), width_ratios=[1.35, 1],
                                layout="constrained")
    for variant in ("resnet18", "direct", "joint"):
        label, color, _, _ = STYLES[variant]
        history = json.loads((output / f"{variant}-history.json").read_text())
        epochs = [row["epoch"] for row in history]
        best = min(history, key=lambda row: row["validation"]["error_px"])
        xy.plot(epochs, [row["train"]["error_px"] for row in history], "--", color=color, alpha=.65)
        xy.plot(epochs, [row["validation"]["error_px"] for row in history], color=color, label=label)
        xy.scatter(best["epoch"], best["validation"]["error_px"], color=color, s=24, zorder=3)
        if variant == "joint":
            aux.plot(epochs, [row["train"]["aux_mse"] for row in history], "--", color=color,
                     alpha=.65, label="Training")
            aux.plot(epochs, [row["validation"]["aux_mse"] for row in history], color=color,
                     label="Validation")
            aux.scatter(best["epoch"], best["validation"]["aux_mse"], color=color, s=24, zorder=3)
    xy.set(xlabel="Epoch", ylabel="Mean centroid error (px)", title="Coordinate forecasting", yscale="log")
    aux.set(xlabel="Epoch", ylabel="Future embedding MSE", title="Joint auxiliary objective", yscale="log")
    for ax in (xy, aux):
        ax.legend(frameon=False)
        ax.grid(alpha=.12)
    fig.savefig(output / "training-curves.png", dpi=200)
    plt.close(fig)


def plot_examples(output):
    with np.load(output / "test.npz", allow_pickle=False) as cache:
        images = cache["image"][:2, 0]
    with np.load(output / "test-predictions.npz", allow_pickle=False) as raw:
        items = {key: raw[key][:2] for key in ("sample_id", "target_xy", *STYLES)}
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.4))
    fig.subplots_adjust(left=.075, right=.985, top=.88, bottom=.22, wspace=.23)
    # Use the same spatial scale in both crops.
    points = np.stack([items[key] for key in (*STYLES, "target_xy")], axis=1)
    half_width = max(5, float(np.ptp(points, axis=1).max()) / 2 + 2.5)
    for index, ax in enumerate(axes):
        ax.imshow(images[index], cmap="Greys_r", vmin=-170, vmax=315)
        for key, (label, color, marker, size) in STYLES.items():
            style = {"c": color} if marker == "x" else {"facecolors": "none", "edgecolors": color}
            artist = ax.scatter(*items[key][index], s=size, marker=marker, label=label,
                                linewidths=1.8, **style)
            artist.set_path_effects([effects.Stroke(linewidth=3, foreground="#202020"), effects.Normal()])
        ax.scatter(*items["target_xy"][index], marker="*", s=125, facecolors="#FFF176",
                   edgecolors="#1D1D1D", linewidths=1.1, zorder=6, label="Frame 99 ground truth")
        x, y = (points[index].min(axis=0) + points[index].max(axis=0)) / 2
        trajectory = items["sample_id"][index].split("/")[-1]
        ax.set(xlim=(x-half_width, x+half_width), ylim=(y+half_width, y-half_width),
               aspect="equal", xlabel="x (px)", ylabel="y (px)", title=f"Test trajectory {trajectory}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend([handles[-1], *handles[:-1]], [labels[-1], *labels[:-1]],
               loc="lower center", bbox_to_anchor=(.5, .02), ncol=5, frameon=False, fontsize=9)
    fig.savefig(output / "test-examples-zoom.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot_curves(args.output)
    plot_examples(args.output)
