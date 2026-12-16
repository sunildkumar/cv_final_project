"""Render a matched validation rollout from bottle_trajectory replay output."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def mark_direction(ax, path, color, fractions):
    distances = np.r_[0, np.linalg.norm(np.diff(path, axis=0), axis=1)].cumsum()
    for fraction in fractions:
        idx = min(len(path) - 2, np.searchsorted(distances, distances[-1] * fraction))
        start, stop = path[idx], path[idx + 1]
        if np.linalg.norm(stop - start) > 0:
            ax.annotate("", xy=start + 0.91 * (stop - start), xytext=start + 0.1 * (stop - start),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5,
                                        mutation_scale=13, shrinkA=0, shrinkB=0), zorder=4)


def render(report, path):
    actual, forecast = np.asarray(report["actual"]), np.asarray(report["predicted"])
    frames = np.asarray(report["frame_actual"])
    targets = np.asarray(report["frame_targets"])
    matched = np.searchsorted(frames, targets)
    if not np.array_equal(frames[matched], targets):
        raise ValueError("a forecast target does not match an observed endpoint")
    fps = report["fps"]
    ink, blue, amber, gray = "#172838", "#176187", "#B14B21", "#596A75"
    fig, ax = plt.subplots(figsize=(10.3, 7.5), layout=None)
    fig.subplots_adjust(left=0.105, right=0.967, top=0.779, bottom=0.235)
    fig.patch.set_facecolor("#F7F8F6")
    ax.set_facecolor("#FFFFFF")
    ax.set_axisbelow(True)
    ax.grid(color="#E9EEEF", linewidth=0.85)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#CBD4D7")
    ax.tick_params(colors=gray, labelsize=10, length=0, pad=6)
    variance = 100 * np.asarray(report["explained_variance_ratio"])
    ax.set_xlabel(f"PC 1  ·  {variance[0]:.1f}% of training variance", color=ink, labelpad=10)
    ax.set_ylabel(f"PC 2  ·  {variance[1]:.1f}% of training variance", color=ink, labelpad=10)

    anchors = (0, len(forecast) // 2, len(forecast) - 1)
    for index in anchors:
        pair = np.array([actual[matched[index]], forecast[index]])
        ax.plot(*pair.T, color="#73828A", linewidth=1, dashes=(2, 3), alpha=0.65, zorder=2)
    ax.plot(*actual.T, color=blue, linewidth=2.1, zorder=3)
    ax.scatter(*actual.T, s=10, color=blue, alpha=0.72, linewidth=0, zorder=4)
    ax.plot(*forecast.T, color=amber, linewidth=1.7, alpha=0.84, dashes=(4, 3), zorder=3)
    ax.scatter(*forecast.T, s=12, color=amber, alpha=0.74, linewidth=0, zorder=4)
    mark_direction(ax, actual, blue, (0.07, 0.26, 0.68, 0.87))
    mark_direction(ax, forecast, amber, (0.15, 0.65, 0.87))

    for index in anchors:
        x, y = actual[matched[index]]
        ax.scatter(x, y, color=blue, s=29, edgecolor="white", linewidth=0.8, zorder=5)
        x, y = forecast[index]
        ax.scatter(x, y, color=amber, s=29, edgecolor="white", linewidth=0.8, zorder=5)
        # Label the observed endpoints of selected target-time links.
        ax.annotate(f"{targets[index] / fps:.2f} s", actual[matched[index]],
                    xytext=(6, -10), textcoords="offset points", ha="left", va="top",
                    fontsize=9, fontweight="bold", color=ink, zorder=6,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.6))

    for index, name, offset, align in ((0, "Start", (5, 22), "left"),
                                        (-1, "End", (8, 9), "left")):
        ax.scatter(*actual[index], s=40, color="white", edgecolor=blue, linewidth=1.35, zorder=6)
        ax.annotate(f"{name}  {frames[index] / fps:.2f} s", actual[index],
                    xytext=offset, textcoords="offset points", ha=align, va="bottom",
                    fontsize=9, color=blue, fontweight="bold", zorder=7,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.6))

    ax.margins(x=0.115, y=0.12)
    ax.set_aspect("equal", adjustable="datalim")
    scene = report["scene"].rsplit("-", 1)[-1]
    outcome = report["outcome"].replace("_", " ")
    fig.text(0.105, 0.951, "BOTTLE FORECASTING  /  VALIDATION", color=blue,
             fontsize=10, fontweight="bold")
    fig.text(0.105, 0.893, "One rollout in embedding space", color=ink,
             fontsize=27, fontweight="bold")
    fig.text(0.105, 0.849,
             f"Scene {scene}  ·  Failure ({outcome})  ·  {len(forecast)} matched two-second forecasts",
             color=gray, fontsize=11)
    legend = [
        Line2D([0], [0], color=blue, marker="o", markersize=4, label="Observed clip path"),
        Line2D([0], [0], color=amber, dashes=(4, 3), marker="o", markersize=4,
               label="MLP forecasts at target time"),
        Line2D([0], [0], color="#73828A", dashes=(2, 3), label="Selected same-time pairs"),
    ]
    fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(0.10, 0.105), ncols=3,
               frameon=False, labelcolor=ink, fontsize=10, handlelength=2.8, columnspacing=2.0)
    fig.text(0.105, 0.074,
             "Arrows follow increasing clip-end time. Each forecast uses a clip ending 2.00 s earlier.",
             color=gray, fontsize=9)
    fig.text(0.105, 0.045,
             f"Shared PCA fit on {report['training_windows']:,} training current clips  ·  "
             f"MLP seed {report['replay']['seed']}  ·  PC 1–2 retain {variance.sum():.1f}% of training variance",
             color=gray, fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=210, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    render(json.loads(args.trajectory.read_text()), args.figure)


if __name__ == "__main__":
    main()
