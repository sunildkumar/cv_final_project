"""Render the frozen oracle substitution diagnostics as PNG and vector PDF."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTCOMES = {"stable": "#007b78", "unstable": "#aa4d29"}
METHOD_NAMES = {"actual": "Actual future", "identity": "Identity",
                "mlp": "MLP", "transformer": "Transformer"}
METHOD_COLORS = {"identity": "#586573", "mlp": "#2374ad", "transformer": "#7956a2"}
MARKERS = {"identity": "s", "mlp": "o", "transformer": "^"}


def save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=180, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(output / f"{name}.pdf",
                metadata={"CreationDate": None, "ModDate": None},
                bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def scatter(bundle, output, primary_only=False):
    head = list(bundle["heads"]).index("oracle")
    logits, thresholds = bundle["logits"][head], bundle["thresholds"][head]
    methods, labels = bundle["methods"], bundle["labels"]
    leads = bundle["leads_frames"] / 20
    leads_shown = np.flatnonzero(leads == 0.8) if primary_only else np.arange(len(leads))
    bounds = (min(logits[:, leads_shown].min(), thresholds[leads_shown].min()),
              max(logits[:, leads_shown].max(), thresholds[leads_shown].max()))
    pad = (bounds[1] - bounds[0]) * 0.05
    limits = bounds[0] - pad, bounds[1] + pad
    fig, axes = plt.subplots(len(leads_shown), len(methods) - 1, figsize=(9.2, 2.7 * len(leads_shown) + 0.9),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    for row, j in enumerate(leads_shown):
        for col, method in enumerate(methods[1:]):
            ax = axes[row, col]
            ax.plot(limits, limits, color="#85929e", linewidth=1)
            ax.axvline(thresholds[j], linestyle="--", color="#5a626a", linewidth=0.8)
            ax.axhline(thresholds[j], linestyle="--", color="#5a626a", linewidth=0.8)
            for label, outcome in ((1, "stable"), (0, "unstable")):
                mask = labels == label
                ax.scatter(logits[0, j, mask], logits[col + 1, j, mask], s=16, marker="o" if label else "^",
                           color=OUTCOMES[outcome], label=outcome.capitalize(), alpha=0.75,
                           edgecolors="white", linewidths=0.3)
            ax.set(xlim=limits, ylim=limits, aspect="equal")
            if row == 0:
                ax.set_title(METHOD_NAMES[method], weight="semibold")
            if col == 0:
                ax.set_ylabel(f"{leads[j]:g} s before release\nScore with substitute")
            if row == len(leads_shown) - 1:
                ax.set_xlabel("Score with actual future")
    axes[0, -1].legend(loc="upper left", markerscale=1.2, frameon=False, fontsize=8)
    fig.suptitle("Frozen current + future oracle\nDashed lines mark the original validation threshold", weight="semibold")
    save(fig, output, "bottle-oracle-scatter-0p8s" if primary_only else "bottle-oracle-scatter-all-leads")


def _point_interval(ax, x, y, low, high, color, marker, label=None):
    ax.vlines(x, low, high, color=color, linewidth=1.9)
    ax.scatter(x, y, color=color, marker=marker, s=44, zorder=3, label=label)


def separation(index, output):
    methods = tuple(METHOD_NAMES)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
    ax_means, ax_shrink = axes
    lead = 0.8
    for x, method in enumerate(methods):
        row = index[method, lead]
        for offset, outcome in ((-0.1, "unstable"), (0.1, "stable")):
            stats = row["class_stats"][outcome]
            _point_interval(ax_means, x + offset, stats["future_mean"], *stats["future_mean_ci95"],
                            OUTCOMES[outcome], "^" if outcome == "unstable" else "o",
                            outcome.capitalize() if x == 0 else None)
        if x:
            gap = row["future_gap_shrinkage"]
            _point_interval(ax_shrink, x, gap["value"], *gap["ci95"],
                            METHOD_COLORS[method], MARKERS[method])
    ax_means.set_title("Future contribution by outcome", weight="semibold")
    ax_means.set_ylabel("Mean future contribution (logit units)")
    ax_means.set_xticks(range(len(methods)), [METHOD_NAMES[m] for m in methods])
    ax_means.legend(frameon=False)
    ax_shrink.set_title("Loss of stable–unstable separation", weight="semibold")
    ax_shrink.set_ylabel("Actual gap − substituted gap (logit units)")
    ax_shrink.set_xticks(range(1, len(methods)), [METHOD_NAMES[m] for m in methods[1:]])
    ax_shrink.set_xlim(0.5, len(methods) - 0.5)
    ax_shrink.axhline(0, linestyle="--", color="#85929e", linewidth=1)
    for ax in axes:
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    fig.suptitle("0.8 s before release · 60 attempts in 24 scenes · 95% paired scene-bootstrap intervals",
                 weight="semibold")
    save(fig, output, "bottle-oracle-outcome-separation")


def variance_and_error(index, output):
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 5.3), sharex=True, layout="constrained")
    leads = sorted({lead for _, lead in index})
    panels = (
        ("Future score variance", ("future_contribution", "variance_ratio"), "Ratio to actual"),
        ("Joint logit variance", ("joint_logit", "variance_ratio"), "Ratio to actual"),
        ("Global feature variance", ("global_variance_ratio",), "Ratio to actual"),
        ("MSE along oracle direction", ("projected_mse_ratio_vs_identity",), "Ratio to identity"),
        ("Global feature MSE", ("global_mse_ratio_vs_identity",), "Ratio to identity"),
    )
    for ax, (title, keys, ylabel) in zip(axes.flat, panels):
        for method, color in METHOD_COLORS.items():
            y = []
            for lead in leads:
                value = index[method, lead]
                for key in keys:
                    value = value[key]
                y.append(np.nan if value is None else value)
            ax.plot(leads, y, color=color, marker=MARKERS[method], label=METHOD_NAMES[method], markersize=4)
        ax.axhline(1, linestyle="--", color="#85929e", linewidth=0.8)
        ax.axvspan(0.76, 0.84, color="#85929e", alpha=0.12, linewidth=0)
        ax.grid(axis="y", alpha=0.18)
        ax.set(title=title, ylabel=ylabel, xticks=leads)
        ax.tick_params(axis="x", labelbottom=True)
        if keys[0].endswith("_mse_ratio_vs_identity"):
            ax.set_xlabel("Seconds before release")
    last = axes[-1, -1]
    handles, labels = axes[0, 0].get_legend_handles_labels()
    last.legend(handles, labels, loc="center", frameon=False)
    last.set_axis_off()
    fig.suptitle("Forecast spread and error under the frozen joint oracle", weight="semibold")
    save(fig, output, "bottle-oracle-variance-and-error")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="directory containing diagnostics JSON and NPZ")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = json.loads((args.results / "results.json").read_text())
    index = {(row["method"], row["lead_s"]): row for row in report["rows"] if row["head"] == "oracle"}
    with np.load(args.results / "scores-and-bootstrap.npz", allow_pickle=False) as bundle:
        scatter(bundle, args.output, primary_only=True)
        scatter(bundle, args.output)
    separation(index, args.output)
    variance_and_error(index, args.output)


if __name__ == "__main__":
    main()
