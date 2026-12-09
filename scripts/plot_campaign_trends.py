"""Paired-seed trends for the two sealed pooled test comparisons."""

import argparse, csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator

INK = "#192e42"
MUTED = "#536577"


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=180, facecolor="white")
    plt.close(fig)


def trend(rows, x, scaling, out):
    title = (
        "More training scenes improved early warnings"
        if scaling
        else "How does the training horizon affect early warnings?"
    )
    xlabel = "Training scenes" if scaling else "Training horizon (s)"
    fig, axes = plt.subplots(1, 3, figsize=(16, 8))
    fig.subplots_adjust(left=0.075, right=0.977, bottom=0.25, top=0.70, wspace=0.30)
    fig.text(0.048, 0.90, title, fontsize=29, weight="bold", color=INK)
    fig.text(
        0.05,
        0.813,
        "Held-out LIBERO task 3   /   Pooled MLP   /   Same 3.2 s warning window for every model",
        fontsize=20,
        color=MUTED,
    )
    specs = [
        ("timely", 98, "Timely first warning", "98 failed rollouts", "#007e79"),
        ("false_alarms", 44, "False alarm", "44 successful rollouts", "#bd5820"),
        ("preonset_ap", 1, "Pre-onset AP", "1,556 active clips", "#225f9f"),
    ]
    for ax, (key, den, title, n, color) in zip(axes, specs):
        values = np.array(
            [[float(rows[h, s][key]) / den for h in x] for s in (2026, 2027, 2028)]
        )
        means = values.mean(0)
        for y in values:
            ax.plot(x, y, "o-", color=color, alpha=0.34, lw=1.9, ms=7)
        ax.plot(
            x,
            means,
            "o-",
            color=color,
            lw=3.8,
            ms=10,
            markeredgecolor="white",
            markeredgewidth=1.2,
        )
        if key != "preonset_ap":
            ax.set_ylim(0, 0.31 if key == "timely" else 0.21)
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        else:
            ax.set_ylim(0.38, 0.57)
        for i, (h, y) in enumerate(zip(x, means)):
            label = f"{y:.1%}" if key != "preonset_ap" else f"{y:.3f}"
            ax.annotate(
                label,
                (h, max(values[:, i])),
                xytext=(
                    (-13 if i == 0 else 13 if i == 1 else 0) if not scaling else 0,
                    10,
                ),
                textcoords="offset points",
                ha="center",
                fontsize=15,
                color=color,
                weight="bold",
            )
        ax.set_xticks(x)
        ax.margins(x=0.15)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.tick_params(labelsize=15, length=0, pad=8, colors=INK)
        ax.set_xlabel(xlabel, fontsize=16, labelpad=12, color=INK)
        ax.set_title(title + "\n" + n, fontsize=18, color=INK, pad=16)
        ax.grid(axis="y", alpha=0.18)
        ax.spines[:].set_visible(False)
    fig.text(
        0.05,
        0.10,
        "Bold lines and labels show means. Light lines connect the same seed across runs (2026, 2027, 2028).",
        fontsize=16,
        color=INK,
    )
    fig.text(
        0.05,
        0.045,
        "Thresholds were frozen at a 5% validation false-alarm budget. A timely first alarm falls within 3.2 s before annotated onset.",
        fontsize=15,
        color=MUTED,
    )
    save(fig, out, "scene-trends" if scaling else "horizon-trends")


def weights(table, out):
    rows = {r["run"]: r for r in read(table)}
    names = [
        "followups/bs1match/raw",
        "followups/lambda10/aux",
        "followups/lambda100/aux",
    ]
    live = any(rows[k]["complete"] != "True" for k in names)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.7))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.70, bottom=0.25, wspace=0.26)
    fig.text(
        0.055,
        0.90,
        "Does a stronger future-prediction loss help?",
        fontsize=26,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.055,
        0.812,
        "Validation   /   1,422 pre-onset clips   /   3.2 s horizon   /   Seed 2026   /   First peak pre-onset AP",
        fontsize=17,
        color=MUTED,
    )
    for ax, key, title in zip(
        axes,
        ["val_preonset_ap", "val_preonset_bce"],
        ["Pre-onset average precision", "Pre-onset binary cross-entropy"],
    ):
        for xs, ks, c, label in [
            ([0, 10, 100], names, "#007e79", "RTX 3090"),
            ([0, 1], ["production/raw", "production/aux"], "#7954aa", "RTX 4090"),
        ]:
            ys = [float(rows[k][key]) for k in ks]
            ax.plot(xs, ys, "o-", lw=2.8, ms=9, color=c, label=label)
            for x, y in zip(xs, ys):
                ax.annotate(
                    f"{y:.3f}",
                    (x, y),
                    xytext=(0, 12 if c == "#7954aa" else -20),
                    textcoords="offset points",
                    ha="center",
                    color=c,
                    fontsize=14,
                )
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xticks([0, 1, 10, 100], labels=["0", "1", "10", "100"])
        ax.set_xlabel("Auxiliary weight λ (log scale above 1)", fontsize=14)
        ax.set_title(title, fontsize=18)
        ax.margins(x=0.13, y=0.38)
        ax.tick_params(labelsize=13)
        ax.grid(alpha=0.17)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.065),
        ncol=2,
        frameon=False,
        fontsize=14,
    )
    fig.text(
        0.5,
        0.035,
        ("Interim best checkpoints. " if live else "")
        + "Compare within hardware. CUDA random states differ across GPUs. λ = 0 is classification alone.",
        ha="center",
        fontsize=13,
        color=MUTED,
    )
    save(fig, out, "aux-weight-trends")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("horizons", "scaling", "fits", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    h = {
        (float(r["train_seconds"]), int(r["seed"])): r
        for r in read(a.horizons)
        if r["arm"] == "pooled" and float(r["score_seconds"]) == 3.2
    }
    s = {(140, k): r for (x, k), r in h.items() if x == 3.2}
    for r in read(a.scaling):
        tag = Path(r["fit"]).parent.name.split("-")[0]
        if r["arm"] == "pooled" and tag.startswith("extra"):
            s[140 + int(tag[5:]), int(r["seed"])] = r
    trend(h, [0.8, 1.6, 3.2, 4.8], False, a.out)
    trend(s, [140, 190, 280], True, a.out)
    weights(a.fits, a.out)
