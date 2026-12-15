"""Plot validation performance, paired differences, and class prevalence by horizon."""

import argparse
import json
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("summary", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()

    import matplotlib.pyplot as plt
    import numpy as np

    records = json.loads(args.summary.read_text())["horizons"]
    keys = sorted(records, key=int)
    records = [records[key] for key in keys]
    seconds = np.array([float(key) / record["coverage"]["fps"] for key, record in zip(keys, records, strict=True)])
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 8.1), height_ratios=[1.35, 1, 1])
    for arm, label, color in (
        ("current", "Current", "#2F5597"),
        ("oracle", "Current + actual future", "#227065"),
        ("forecast", "Current + forecast", "#B45221"),
    ):
        metrics = [record["methods"][arm] for record in records]
        estimate = np.asarray([metric["mean_macro_f1"] for metric in metrics]) * 100
        bounds = np.asarray([metric["ci95"] for metric in metrics]) * 100
        axes[0].plot(seconds, estimate, "o-", color=color, label=label)
        axes[0].fill_between(seconds, *bounds.T, color=color, alpha=.13)
    axes[0].set_ylabel("Macro-F1 (%)")
    fig.subplots_adjust(left=.12, right=.96, bottom=.105, top=.825, hspace=.19)
    fig.text(.12, .946, "Bottle placement forecasts across five horizons", fontsize=17, weight="bold")
    fig.text(.12, .907, "30 validation scenes   /   Three seeds   /   95% scene-bootstrap intervals", fontsize=11)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3, frameon=False, borderaxespad=0)
    paired = [r["paired_macro_f1"]["forecast_minus_current"] for r in records]
    center = np.array([r["mean"] for r in paired]) * 100
    lower, upper = np.array([r["ci95"] for r in paired]).T * 100
    axes[1].axhline(0, ls="--", lw=1.3, color="#626f7f")
    axes[1].errorbar(seconds, center, yerr=[center-lower, upper-center], fmt="o", color="#B45221", capsize=5)
    axes[1].set_ylabel("Forecast gain\n(F1 points)")
    matched = np.asarray([record["windows"] for record in records])
    prevalence = np.asarray([record["class_counts"] for record in records]) / matched[:, None] * 100
    for index, label, color in (
        (0, "Continue", "#495F75"), (1, "Fail", "#A84230"), (2, "Complete", "#227065"),
    ):
        axes[2].plot(seconds, prevalence[:, index], "o-", label=label, color=color)
    axes[2].set_ylabel("Matched windows (%)")
    axes[2].set_xlabel("Forecast horizon in seconds and matched validation windows")
    axes[2].set_xticks(seconds, [f"{h:g} s\n{n:,}" for h, n in zip(seconds, matched, strict=True)])
    axes[2].legend(loc="best", frameon=False)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.2)
    fig.savefig(args.output, dpi=130)


if __name__ == "__main__":
    main()
