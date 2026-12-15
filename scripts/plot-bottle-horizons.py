"""Plot validation performance, future coverage, and class prevalence by horizon."""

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
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7, 8), layout="constrained")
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
    axes[0].legend(loc="best", frameon=False)

    category_counts = [record["coverage"]["coverage_by_split"]["validation"] for record in records]
    matched = np.asarray([record["windows"] for record in records])
    known_without_future = np.asarray([
        sum(counts[label]["missing_future"] for label in ("continue", "fail", "complete"))
        for counts in category_counts
    ])
    unknown = np.asarray([sum(counts["unknown"].values()) for counts in category_counts])
    axes[1].stackplot(
        seconds, matched, known_without_future, unknown,
        labels=("Known + future", "Known, missing future", "Unknown target"),
        colors=("#7FAFCC", "#E3AA64", "#A0A9B2"),
    )
    axes[1].set_ylabel("Validation windows")
    axes[1].legend(loc="best", frameon=False)

    prevalence = np.asarray([record["class_counts"] for record in records]) / matched[:, None] * 100
    for index, label, color in (
        (0, "Continue", "#495F75"), (1, "Fail", "#A84230"), (2, "Complete", "#227065"),
    ):
        axes[2].plot(seconds, prevalence[:, index], "o-", label=label, color=color)
    axes[2].set_ylabel("Matched windows (%)")
    axes[2].set_xlabel("Forecast horizon (s)")
    axes[2].set_xticks(seconds)
    axes[2].legend(loc="best", frameon=False)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.2)
    fig.savefig(args.output, dpi=200)


if __name__ == "__main__":
    main()
