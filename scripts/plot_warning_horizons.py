"""Plot alarm performance at native and fixed scoring horizons."""

import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

H = [0.8, 1.6, 3.2, 4.8]
METRICS = [
    ("preonset_ap", "Pre-onset average precision"),
    ("timely", "Timely first warnings"),
    ("gaussian_timely_credit", "Five-label warning credit"),
]


def save(fig, out, name):
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"{name}.{ext}", dpi=180)
    plt.close(fig)


def plot(rows, out, split):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey="col")
    fig.subplots_adjust(
        left=0.13, right=0.97, bottom=0.18, top=0.78, wspace=0.23, hspace=0.22
    )
    fig.suptitle(
        "Does training farther ahead improve warnings?",
        fontsize=24,
        weight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.874,
        f"Pooled MLP   /   Original moderate {split}   /   All active clips   /   5% validation alarm budget",
        ha="center",
        fontsize=16,
    )
    seeds = sorted({int(r["seed"]) for r in rows})
    for i, (mode, color) in enumerate(
        [("Own horizon", "#2463a5"), ("Fixed 3.2 s", "#008474")]
    ):
        rr = [
            r
            for r in rows
            if float(r["score_seconds"])
            == (float(r["train_seconds"]) if i == 0 else 3.2)
        ]
        for j, (key, title) in enumerate(METRICS):
            ax = axes[i, j]
            if not i:
                ax.set_title(title, pad=13, fontsize=16)
            if not j:
                ax.set_ylabel(mode, weight="bold", color=color)
            values = np.full((len(seeds), len(H)), np.nan)
            for r in rr:
                k = seeds.index(int(r["seed"]))
                h = H.index(float(r["train_seconds"]))
                values[k, h] = float(r[key]) / (
                    int(r["failures"]) if key == "timely" else 1
                )
            for series in values:
                ax.plot(H, series, "o-", color=color, alpha=0.32, lw=1, ms=5)
            means = [
                np.nanmean(v) if np.isfinite(v).any() else np.nan for v in values.T
            ]
            ax.plot(H, means, "o-", color=color, lw=2.8, ms=7)
            if j == 0:
                ax.plot(
                    H,
                    [
                        next(
                            (
                                float(r["pre_prevalence"])
                                for r in rr
                                if float(r["train_seconds"]) == h
                            ),
                            np.nan,
                        )
                        for h in H
                    ],
                    ls="--",
                    color="#687583",
                )
            else:
                ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
            ax.set_xticks(H)
            ax.grid(alpha=0.17)
            if i:
                ax.set_xlabel("Training horizon (s)")
    counts = [
        len({r["seed"] for r in rows if float(r["train_seconds"]) == h}) for h in H
    ]
    fig.text(
        0.5,
        0.071,
        "Thick lines average available seeds. Thin lines show individual seeds. Dashed lines show positive prevalence.",
        ha="center",
        fontsize=13,
    )
    fig.text(
        0.5,
        0.025,
        "Seed counts from left to right   "
        + "  /  ".join(map(str, counts))
        + "     •     The top row changes the scoring target. The bottom row holds it fixed.",
        ha="center",
        fontsize=13,
    )
    save(fig, out, "pooled-horizons")


def intervals(rows, out, split):
    selected = {}
    for r in rows:
        if r["arm"] != "pooled":
            continue
        key = (float(r["train_seconds"]), r["metric"])
        if key not in selected or len(r["seeds"]) > len(selected[key]["seeds"]):
            selected[key] = r
    hs = sorted({h for h, _ in selected})
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.7), sharey=True)
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.24, top=0.68, wspace=0.18)
    fig.suptitle(
        "What changes when we train at a different horizon?",
        fontsize=23,
        weight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.82,
        "Pooled MLP   /   Fixed 3.2 s scoring window   /   Difference from training at 3.2 s, in points",
        ha="center",
        fontsize=16,
    )
    for ax, (metric, title) in zip(
        axes,
        [
            ("pre_ap", "Pre-onset AP"),
            ("timely", "Timely first warnings"),
            ("gaussian_credit", "Five-label warning credit"),
        ],
    ):
        ax.axvline(0, color="#617082", ls="--")
        for i, h in enumerate(hs):
            r = selected[h, metric]
            d, lo, hi = [100 * float(r[k]) for k in ("delta", "low", "high")]
            ax.errorbar(
                d,
                -i,
                xerr=[[d - lo], [hi - d]],
                fmt="o",
                color="#146aa0",
                lw=2.8,
                ms=9,
                capsize=6,
            )
            ax.text(d, -i + 0.2, f"{d:+.1f}", ha="center")
        ax.set_title(title, pad=12)
        ax.set_ylim(-len(hs) + 0.65, 0.55)
        ax.set_yticks(
            -np.arange(len(hs)),
            [
                f"{h:.1f} s   ({len(selected[h, 'pre_ap']['seeds'].split('+'))} seeds)".replace(
                    "1 seeds", "1 seed"
                )
                for h in hs
            ],
        )
        ax.grid(axis="x", alpha=0.15)
    fig.text(
        0.5,
        0.09,
        f"Original moderate {split}. Paired 95% scene bootstrap intervals condition on the available seeds and fixed thresholds.",
        ha="center",
    )
    fig.text(
        0.5,
        0.035,
        "Thresholds target 5% false alarms on validation successes. Positive differences favor the listed training horizon.",
        ha="center",
    )
    save(fig, out, "paired-horizons")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--intervals", type=Path)
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    with a.table.open() as f:
        plot([r for r in csv.DictReader(f) if r["arm"] == "pooled"], a.out, a.split)

    if a.intervals:
        with a.intervals.open() as f:
            intervals(list(csv.DictReader(f)), a.out, a.split)
