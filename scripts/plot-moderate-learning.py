"""Plot validation learning curves and independent annotation repeatability."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

p = argparse.ArgumentParser(description=__doc__)
for name in ("runs", "pairs", "output"):
    p.add_argument(name, type=Path)
a = p.parse_args()
with a.runs.open() as f:
    rows = list(csv.DictReader(f))
drift = np.array(
    [json.loads(line)["absolute_delta"] for line in a.pairs.read_text().splitlines()]
)
if len(drift) != 40 or not np.isfinite(drift).all():
    raise ValueError("expected 40 numeric repeat pairs")
plt.rcParams.update(
    {"font.size": 12, "axes.spines.top": False, "axes.spines.right": False}
)
fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
ax = axes[0]
sizes = sorted({int(r["n"]) for r in rows})
for name, color in (("mlp", "#136283"), ("linear", "#BA5721")):
    for key, style, label in (
        ("val_pre_ap", "-", "observed"),
        ("val_active_pre_ap", "--", "all active"),
    ):
        y = np.array(
            [
                [float(r[key]) for r in rows if r["arm"] == name and int(r["n"]) == n]
                for n in sizes
            ]
        )
        if y.shape != (len(sizes), 3):
            raise ValueError("expected three seeds per size")
        ax.errorbar(
            sizes,
            y.mean(1),
            y.std(1, ddof=1),
            marker="o",
            lw=2,
            capsize=3,
            color=color,
            ls=style,
            label=f"{name.upper() if name == 'mlp' else 'Linear'} · {label}",
        )
ax.set(
    xticks=sizes,
    xlabel="Training scenes",
    ylabel="Validation pre-onset AP",
    ylim=(0.32, 0.73),
)
ax.set_title("MLP gains level off after 190 scenes", loc="left", weight="bold", pad=14)
ax.legend(loc="lower right", fontsize=10, ncol=2, frameon=False)
ax = axes[1]
x = np.unique(drift)
y = np.array([(drift <= t).mean() for t in x])
ax.step(x, y, where="post", color="#136283", lw=2.5)
for t in (0.8, 3.2):
    v = (drift <= t).mean()
    ax.vlines(t, 0, v, color="#BA5721", ls=":")
    ax.scatter([t], [v], color="#BA5721", s=40, zorder=3)
    ax.annotate(
        f"{v:.1%} within {t:g} s",
        (t, v),
        xytext=(6, -23),
        textcoords="offset points",
        fontsize=11,
    )
ax.set(
    xlim=(-0.05, 5.25),
    ylim=(0, 1.05),
    xlabel="Allowed timestamp difference (s)",
    ylabel="Fraction of repeat pairs agreeing",
)
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.set_title("Failure timing varies on repeat", loc="left", weight="bold", pad=14)
for ax in axes:
    ax.grid(axis="y", alpha=0.17)
fig.supxlabel(
    "Moderate Task 3  ·  3.2 s forecast  ·  Bars show one SD across three seeds  ·  Repeat audit uses 40 training scenes",
    fontsize=10,
)
fig.savefig(a.output, dpi=180)
