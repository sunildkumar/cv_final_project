"""Plot physical-pair histories and optional audited motion-stratum comparisons."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


COLORS = {"direct": "#126C93", "aux": "#C45419"}
LABELS = {"direct": "Direct", "aux": "With auxiliary prediction", "copy": "Copy true state",
          "pooled_ridge": "Pooled ridge", "grid_ridge": "Grid ridge"}


def style(ax):
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E3E8EC", linewidth=.8)
    ax.tick_params(length=0, pad=6)


def save(fig, path):
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=180, bbox_inches="tight")
    plt.close(fig)


def histories(root, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    fig.subplots_adjust(hspace=.55, wspace=.24, top=.81)
    fig.suptitle("Forecasting physical state 3.2 seconds ahead", fontsize=19, weight="bold", y=.99)
    for arm, color in COLORS.items():
        rows = [json.loads(line) for line in (root / arm / "metrics.jsonl").read_text().splitlines()]
        epochs = [r["epoch"] for r in rows]
        best = min(rows, key=lambda r: r["val_mean_cm"])
        for ax, key in zip(axes[0], ("mean_cm", "standardized_mse")):
            for split, line in (("train", "--"), ("val", "-")):
                ax.plot(epochs, [r[split + "_" + key] for r in rows], line, color=color, lw=2)
            ax.scatter(best["epoch"], best["val_" + key], s=50, c=color, edgecolors="white", zorder=3)
        if arm == "aux":
            for split, line in (("train", "--"), ("val", "-")):
                axes[1, 0].plot(epochs, [100 * r[split + "_skill"] for r in rows], line, color=color, lw=2)
            axes[1, 1].plot(epochs, [r["probe_ratio"] for r in rows], color=color, lw=2)
    axes[1, 0].axhline(0, color="#75818B", ls=":")
    axes[1, 1].set_yscale("log")
    for ax, title in zip(axes.flat, ("Mean physical error (cm)", "Standardized state loss",
                                     "Token MSE reduction vs copying (%)", "Auxiliary / state gradient norm (log scale)")):
        style(ax)
        ax.set_title(title, loc="left", fontsize=13)
        ax.set_xlabel("Epoch")
    handles = [Line2D([], [], color=c, lw=3, label=LABELS[a]) for a, c in COLORS.items()]
    handles.extend([Line2D([], [], color="#36424A", ls=s, label=k) for k, s in
                    (("Train", "--"), ("Validation", "-"))])
    handles.append(Line2D([], [], color="#36424A", marker="o", ls="", label="Best validation epoch"))
    fig.legend(handles=handles, ncol=5, loc="upper center", bbox_to_anchor=(.5, .95), frameon=False)
    save(fig, out / "physical-curves")


def strata(report, out):
    arms = [k for k in ("direct", "aux", "pooled_ridge", "grid_ridge", "copy") if k in report]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    fig.subplots_adjust(top=.73, wspace=.18)
    fig.suptitle("Validation error by object motion", fontsize=19, weight="bold")
    for ax, group in zip(axes, ("bowl", "gripper", "drawer")):
        style(ax)
        for i, arm in enumerate(arms):
            row = report[arm].get("scores", report[arm])
            color = (COLORS | {"copy": "#989FA5", "pooled_ridge": "#674F88", "grid_ridge": "#3F8874"})[arm]
            ax.bar(np.arange(2) + .16 * (i - (len(arms) - 1) / 2),
                   [row[group + "_" + k + "_cm"] for k in ("stationary", "moving")],
                   width=.15, color=color, label=LABELS[arm])
        ax.set_xticks([0, 1], ["Under 2 cm", "At least 2 cm"])
        ax.set_title(group.capitalize(), loc="left")
    axes[0].set_ylabel("Mean error (cm)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=len(arms), loc="upper center",
               bbox_to_anchor=(.5, .93), frameon=False)
    fig.text(.5, -.03, "Groups use true endpoint displacement. The copy baseline receives true current state.",
             ha="center", color="#46515D")
    save(fig, out / "physical-motion")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    histories(args.root, args.output)
    if args.audit:
        strata(json.loads(args.audit.read_text()), args.output)
