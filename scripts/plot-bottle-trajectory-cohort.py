"""Plot time-matched preterminal paths and full-space cohort contrasts."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

INK, MUTED, GRID = "#1B2C3B", "#4D606E", "#E8EDEF"
COLORS = {"success": "#0E6688", "failure": "#A74625"}
CONTRASTS = (
    ("same_outcome_minus_within_2s", "Same outcome · between − within", "2 s"),
    ("other_minus_same_outcome_2s", "Other outcome − same outcome", "2 s"),
    ("other_minus_same_outcome_0s", "Other outcome − same outcome", "same time"),
)


def path_panel(ax, paths, outcome, xlimits, ylimits, pc):
    color = COLORS[outcome]
    mean = paths.mean(axis=0)
    for path in paths:
        ax.plot(*path.T, color=color, linewidth=1.05, alpha=0.23)
    ax.plot(*mean.T, color=color, linewidth=2.7, zorder=3)
    ax.scatter(*mean[1:].T, s=16, color=color, zorder=4)
    ax.scatter(*mean[0], s=44, facecolor="white", edgecolor=color, linewidth=1.6, zorder=5)
    ax.scatter(*mean[-1], s=44, marker="s", color=color, zorder=5)
    for index in (2, 6):
        a, b = mean[index:index + 2]
        ax.annotate("", xy=a + 0.87 * (b - a), xytext=a + 0.1 * (b - a),
                    arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.7,
                                    shrinkA=0, shrinkB=0, mutation_scale=13), zorder=5)
    ax.set(xlim=xlimits, ylim=ylimits, aspect="equal",
           xlabel=f"PC 1 · {pc[0]:.1f}% of training variance")
    ax.grid(color=GRID)
    ax.set_title(f"{outcome.capitalize()}  ·  {len(paths)} scenes", color=color, loc="left",
                 fontweight="bold", pad=9)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelcolor=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)


def contrast_panel(ax, distances):
    for index, (key, _, _) in enumerate(CONTRASTS):
        for offset, (outcome, color) in zip((-0.13, 0.13), COLORS.items(), strict=True):
            item = distances[outcome][key]
            point = item["point"]
            lo, hi = item["interval"]
            y = index + offset
            ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round")
            ax.scatter(point, y, s=34, color=color, zorder=4)
    ax.axvline(0, color="#84939C", lw=1)
    ax.set_yticks(range(len(CONTRASTS)),
                  [f"{label}  ({lag})" for _, label, lag in CONTRASTS])
    ax.set_ylim(len(CONTRASTS) - 0.55, -0.55)
    ax.set_xlabel("Difference in full-embedding RMSE  ·  95% scene bootstrap intervals")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelcolor=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)


def render(report, output):
    paths = {outcome: np.asarray(report["projected"][outcome]) for outcome in COLORS}
    all_points = np.concatenate(list(paths.values())).reshape(-1, 2)
    extent = np.ptp(all_points, axis=0)
    lower = all_points.min(axis=0) - 0.09 * extent
    upper = all_points.max(axis=0) + 0.09 * extent
    pc = 100 * np.asarray(report["explained_variance_ratio"])

    fig = plt.figure(figsize=(11, 9.8), facecolor="#F7F8F6")
    grid = fig.add_gridspec(1, 2, left=0.12, right=0.95, top=0.79, bottom=0.47, wspace=0.16)
    axes = grid.subplots(sharex=True, sharey=True)
    for ax, (outcome, points) in zip(axes, paths.items(), strict=True):
        path_panel(ax, points, outcome, (lower[0], upper[0]), (lower[1], upper[1]), pc)
    axes[0].set_ylabel(f"PC 2 · {pc[1]:.1f}% of training variance", color=INK)
    fig.text(0.12, 0.943, "BOTTLE FORECASTING  /  VALIDATION", color=COLORS["success"],
             fontsize=10, fontweight="bold")
    fig.text(0.12, 0.899, "Successful and failed rollout paths", color=INK,
             fontsize=26, fontweight="bold")
    fig.text(0.12, 0.855,
             f"Matched clip times before terminal confirmation  ·  Training PCA retains {pc.sum():.1f}% of variance",
             color=MUTED, fontsize=11)
    handles = [
        Line2D([], [], color=MUTED, alpha=0.4, label="Individual scenes"),
        Line2D([], [], color=MUTED, linewidth=2.7, label="Group mean path"),
        Line2D([], [], color=MUTED, linestyle="none", marker="o", markerfacecolor="white", label="0.75 s"),
        Line2D([], [], color=MUTED, linestyle="none", marker="s", label="4.75 s"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, 0.387),
               frameon=False, ncols=4, labelcolor=INK)
    fig.text(0.12, 0.347, "Time-matched distance comparisons", color=INK,
             fontsize=16, fontweight="bold")
    fig.text(0.795, 0.347, "Success anchors", color=COLORS["success"], fontsize=9, ha="right")
    fig.text(0.949, 0.347, "Failure anchors", color=COLORS["failure"], fontsize=9, ha="right")
    bottom = fig.add_axes((0.405, 0.167, 0.545, 0.158), facecolor="white")
    contrast_panel(bottom, report["distances"])
    fig.text(0.12, 0.084,
             "Cohort includes only episodes with a terminal event confirmed after 4.75 s.",
             color=MUTED, fontsize=10)
    fig.text(0.12, 0.056,
             "Scene appearance can contribute to distances between rollouts.",
             color=MUTED, fontsize=10)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=205, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    render(json.loads(args.cohort.read_text()), args.figure)


if __name__ == "__main__":
    main()
