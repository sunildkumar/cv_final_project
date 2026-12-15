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
        "More training trajectories improved early warnings"
        if scaling
        else "How does the training horizon affect early warnings?"
    )
    xlabel = "Eligible training trajectories" if scaling else "Training horizon (s)"
    fig, axes = plt.subplots(1, 3, figsize=(16, 8))
    fig.subplots_adjust(left=0.075, right=0.977, bottom=0.25, top=0.65, wspace=0.30)
    fig.text(0.048, 0.90, title, fontsize=29, weight="bold", color=INK)
    fig.text(
        0.05,
        0.813,
        "TEST     Pooled MLP   ·   LIBERO task 3   ·   Fixed 3.2 s scoring window",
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
            ax.set_ylim(0.35, 0.57)
        for i, (h, y) in enumerate(zip(x, means)):
            label = f"{y:.1%}" if key != "preonset_ap" else f"{y:.3f}"
            ax.annotate(
                label,
                (h, y),
                xytext=((18, 23) if i == 0 else (9, -25) if i == 1 else (0, 19))
                if not scaling
                else (0, 22),
                arrowprops=dict(arrowstyle="-", color=color, lw=1.1, shrinkB=6),
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9),
                textcoords="offset points",
                ha="center",
                fontsize=18,
                color=color,
                weight="bold",
            )
        ax.set_xticks(x)
        ax.margins(x=0.15)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.tick_params(labelsize=17, length=0, pad=8, colors=INK)
        ax.set_xlabel(xlabel, fontsize=19, labelpad=12, color=INK)
        ax.set_title(title + "\n" + n, fontsize=20, color=INK, pad=16)
        ax.grid(axis="y", alpha=0.18)
        ax.spines[:].set_visible(False)
    fig.text(
        0.05,
        0.10,
        "Bold lines show the mean. Light lines track each of three seeds.",
        fontsize=18,
        color=INK,
    )
    fig.text(
        0.05,
        0.045,
        "Thresholds were fixed on validation at a 5% false-alarm budget.",
        fontsize=17,
        color=MUTED,
    )
    save(fig, out, "scene-trends" if scaling else "horizon-trends")


def weights(table, out):
    rows = {r["run"]: r for r in read(table)}
    groups = [
        [
            "production/raw",
            "followups/seed2027/raw",
            "followups/seed2028/raw",
        ],
        ["production/aux", "followups/seed2027/aux", "followups/seed2028/aux"],
        ["followups/lambda10/aux"],
        ["followups/lambda100/aux"],
    ]
    live = any(rows[k]["complete"] != "True" for g in groups for k in g)
    pairs = [
        (a, b)
        for a, b in zip(*groups[:2])
        if rows[a]["complete"] == rows[b]["complete"] == "True"
    ]
    groups = [list(g) for g in zip(*pairs)] + [
        [k for k in g if rows[k]["complete"] == "True"] for g in groups[2:]
    ]
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.26, top=0.65, wspace=0.23)
    fig.text(
        0.05,
        0.90,
        "Does a stronger future-prediction loss help?",
        fontsize=30,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.05,
        0.813,
        ("VALIDATION   ·   Interim" if live else "VALIDATION")
        + "     Raw tokens   ·   1,422 pre-onset clips   ·   Fixed 3.2 s scoring window",
        fontsize=20,
        color=MUTED,
    )
    for ax, key, title, c in zip(
        axes,
        ["val_preonset_ap", "val_preonset_bce"],
        ["Average precision   ↑", "Binary cross-entropy   ↓"],
        ["#225f9f", "#007e79"],
    ):
        values = [[float(rows[k][key]) for k in g] for g in groups]
        means = [np.mean(v) if v else np.nan for v in values]
        ax.plot(
            range(4),
            means,
            lw=3.5,
            color=c,
            marker="D",
            ms=12,
            mec="white",
            mew=1.5,
            zorder=4,
        )
        for i, v in enumerate(values):
            if not v:
                continue
            ax.scatter(
                i
                + (np.linspace(-0.16, 0.16, len(v)) if len(v) > 1 else np.array([0.0])),
                v,
                s=95,
                color=c,
                alpha=0.68,
                edgecolor="white",
                zorder=3,
            )
            ax.annotate(
                f"{means[i]:.3f}",
                (i, max(v)),
                xytext=(0, 12),
                textcoords="offset points",
                ha="center",
                fontsize=19,
                weight="bold",
                color=c,
            )
        ax.set_xticks(
            range(4),
            [
                (f"{w}\n(n = {len(g)})" if g else f"{w}\nPending")
                for w, g in zip([0, 1, 10, 100], groups)
            ],
        )
        ax.set_xlabel("Auxiliary loss weight λ", fontsize=20, labelpad=14, color=INK)
        ax.set_title(title, fontsize=22, color=INK, pad=18)
        ax.set_xlim(-0.42, 3.42)
        ax.margins(y=0.30)
        ax.tick_params(labelsize=17, length=0, pad=8, colors=INK)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="y", alpha=0.18)
        ax.spines[:].set_visible(False)
    fig.text(
        0.05,
        0.06,
        "Diamonds show means. Dots show runs. Weights 0 and 1 use matched seeds. Higher weights use one run each.",
        fontsize=18,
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
    sizes = {140: 667, 190: 910, 280: 1346}
    trend(
        {(sizes[n], seed): r for (n, seed), r in s.items()},
        list(sizes.values()),
        True,
        a.out,
    )
    weights(a.fits, a.out)
