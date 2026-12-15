"""Presentation chart from the sealed common-window pooled test table."""

import argparse, csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


def plot(rows, out, scaling=None):
    hs = [0.8, 1.6, 3.2, 4.8]
    runs = {
        (float(r["train_seconds"]), int(r["seed"])): r
        for r in rows
        if r["arm"] == "pooled" and float(r["score_seconds"]) == 3.2
    }
    if len(runs) != 12 or any(
        int(r["failures"]) != 98 or int(r["successes"]) != 44 for r in runs.values()
    ):
        raise ValueError(
            "Expected the 12 sealed pooled fits on 98 failures and 44 successes"
        )
    if scaling is not None:
        runs = {(140, s): r for (h, s), r in runs.items() if h == 3.2}
        hs = [140, 190, 280]
        for r in scaling:
            variant = Path(r["fit"]).parent.name.split("-")[0]
            if variant not in ("extra50", "extra140") or r["arm"] != "pooled":
                continue
            runs[140 + int(variant[5:]), int(r["seed"])] = r
        if len(runs) != 9 or any(
            int(r["failures"]) != 98 or int(r["successes"]) != 44 for r in runs.values()
        ):
            raise ValueError("wrong scaling cohort")
        for h in hs:
            print(
                h,
                {
                    k: np.mean([float(runs[h, s][k]) for s in (2026, 2027, 2028)])
                    for k in ("timely", "false_alarms", "ap", "preonset_ap")
                },
            )
    ink = "#14283b"
    fig = plt.figure(figsize=(14.4, 8.1))
    fig.text(
        0.055,
        0.905,
        "More training scenes improved the timing of failure warnings"
        if scaling is not None
        else "Which training horizon gives the most timely warnings?",
        weight="bold",
        size=25,
        color=ink,
    )
    fig.text(
        0.055,
        0.835,
        "Pooled MLP on held-out LIBERO task 3   /   Every model gets the same 3.2 s warning window",
        size=17,
        color="#475d71",
    )
    ax = fig.add_axes([0.10, 0.235, 0.85, 0.475])
    for offset, key, n, color, name in [
        (-0.17, "timely", 98, "#007e79", "Timely first warning on failures (n = 98)"),
        (0.17, "false_alarms", 44, "#c56424", "Any alarm on successes (n = 44)"),
    ]:
        x = np.arange(len(hs)) + offset
        values = np.array(
            [[100 * int(runs[h, s][key]) / n for s in (2026, 2027, 2028)] for h in hs]
        )
        means = values.mean(1)
        ax.bar(x, means, width=0.30, color=color, alpha=0.92, label=name, zorder=2)
        for i, xx in enumerate(x):
            ax.scatter(
                xx + np.array([-0.065, 0, 0.065]),
                values[i],
                s=65,
                color=color,
                edgecolors="white",
                linewidths=1.7,
                zorder=3,
            )
            ax.text(
                xx,
                max(means[i], *values[i]) + 1.1,
                f"{means[i]:.1f}%",
                ha="center",
                fontsize=18,
                weight="bold",
                color=color,
            )
    ax.set(ylim=(0, 28), yticks=range(0, 26, 5), xticks=np.arange(len(hs)))
    ax.set_xticklabels(
        [str(h) if scaling is not None else f"{h:.1f} s" for h in hs], weight="bold"
    )
    ax.set_xlabel(
        "Training scenes" if scaling is not None else "Training horizon",
        fontsize=17,
        labelpad=11,
        color=ink,
    )
    ax.yaxis.set_major_formatter(PercentFormatter(100, 0))
    ax.tick_params(axis="both", labelsize=16, length=0, pad=8, colors=ink)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        frameon=False,
        ncol=2,
        fontsize=16,
    )
    fig.text(
        0.055,
        0.085,
        "Bars average three seeds. Dots show seeds 2026, 2027 and 2028 from left to right. A timely alarm precedes annotated onset by at most 3.2 s.",
        fontsize=13,
        color=ink,
    )
    fig.text(
        0.055,
        0.038,
        "Each threshold was frozen on validation at a 5% false-alarm budget. The orange bars show the actual test rates.",
        fontsize=14,
        color=ink,
    )
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        stem = (
            "pooled-scene-scaling" if scaling is not None else "pooled-alarm-tradeoff"
        )
        fig.savefig(out / f"{stem}.{ext}", dpi=180, facecolor="white")
    plt.close(fig)
    if scaling is not None:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.subplots_adjust(top=0.72, bottom=0.2, wspace=0.24)
        fig.suptitle(
            "Average precision across training set sizes",
            fontsize=24,
            weight="bold",
            y=0.96,
        )
        fig.text(
            0.5,
            0.82,
            "Pooled MLP   /   Held-out task 3   /   3.2 s forecast   /   Three seeds",
            ha="center",
            fontsize=16,
        )
        for ax, k, title in zip(
            axes,
            ["ap", "preonset_ap"],
            ["All active clips (3,822)", "Before onset, including successes (1,556)"],
        ):
            vals = np.array(
                [[float(runs[h, s][k]) for h in hs] for s in (2026, 2027, 2028)]
            )
            for series in vals:
                ax.plot(hs, series, "o-", color="#007e79", alpha=0.35)
            ax.plot(hs, vals.mean(0), "o-", color="#007e79", lw=3, ms=9)
            for h, v in zip(hs, vals.mean(0)):
                ax.annotate(
                    f"{v:.3f}",
                    (h, v),
                    xytext=(0, 12),
                    textcoords="offset points",
                    ha="center",
                    fontsize=15,
                    weight="bold",
                )
            ax.set_xticks(hs)
            ax.set_xlabel("Training scenes", fontsize=15)
            ax.set_ylabel("Average precision", fontsize=15)
            ax.set_title(title, fontsize=16)
            ax.grid(alpha=0.2)
            ax.tick_params(labelsize=13)
            ax.margins(x=0.14, y=0.35)
        fig.text(
            0.5,
            0.04,
            "Thick lines show seed means. Thin lines show individual seeds. Vertical scales differ.",
            ha="center",
            fontsize=14,
        )
        for ext in ("png", "pdf"):
            fig.savefig(out / f"pooled-scene-ap.{ext}", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--scaling", type=Path)
    a = p.parse_args()
    scaling = None
    if a.scaling:
        with a.scaling.open() as f:
            scaling = list(csv.DictReader(f))
    with a.table.open() as f:
        plot(csv.DictReader(f), a.out, scaling)
