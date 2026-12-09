"""Render support and warning sensitivity for the validation-selected model."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from horizon_sensitivity import HORIZONS, write

COLORS = {"observed": "#165E94", "fixed": "#A7491A", "active": "#19815E"}


def selected(root):
    with (root/"sensitivity.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    winners = {}
    for h in HORIZONS:
        choices = [r for r in rows if int(r["h"]) == h and r["split"] == "val"
                   and r["mode"] == "observed" and r["source"] == "model"]
        winners[h] = sorted(choices, key=lambda r: (-float(r["ap"]), r["name"]))[0]["name"]
    result = [r for r in rows if r["split"] == "test" and r["source"] == "model"
              and r["name"] == winners[int(r["h"])]]
    write(root/"selected.csv", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("original", "moderate", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 11, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    alerts, panels = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    deployment, alarm_axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for j, (title, root) in enumerate((("Original", args.original), ("Moderate", args.moderate))):
        rows = selected(root)
        for mode, color in COLORS.items():
            labels = {"observed": "Observed", "fixed": "Same cutoffs", "active": "Carry terminal state"}
            group = sorted((r for r in rows if r["mode"] == mode), key=lambda r: int(r["h"]))
            for i, metric in enumerate(("ap", "pre_ap")):
                ax = axes[i,j]
                subset = [r for r in group if r[metric]]
                x = [int(r["h"])/20 for r in subset]
                ax.plot(x, [float(r[metric]) for r in subset], color=color, marker="o", label=labels[mode])
                prefix = "pre_" if i else ""
                ax.plot(x, [int(r[prefix+"positive"])/int(r[prefix+"n"]) for r in subset],
                        color=color, linestyle=":", alpha=.8)
                ax.set(ylim=(0, 1), xticks=[h/20 for h in HORIZONS])
                ax.grid(axis="y", alpha=.17)
                if not i:
                    ax.set_title(title)
                else:
                    ax.set_xlabel("Forecast horizon (s)")
        ax = alarm_axes[j]
        for mode, label in (("observed", "Only when horizon is recorded"),
                            ("active", "Every active cutoff")):
            group = sorted((r for r in rows if r["mode"] == mode), key=lambda r: int(r["h"]))
            ax.plot([int(r["h"])/20 for r in group],
                    [int(r["false"])/int(r["successes"]) for r in group],
                    color=COLORS[mode], marker="o", linewidth=2.5, label=label)
            last = group[-1]
            ax.annotate(f'{last["false"]}/{last["successes"]}', (4.8,int(last["false"])/int(last["successes"])),
                        xytext=(6,1), textcoords="offset points", color=COLORS[mode], weight="bold")
        ax.set(title=title, xlabel="Forecast horizon (s)", xticks=[h/20 for h in HORIZONS],
               xlim=(-.15,5.85), ylim=(0,.56))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.2)
        ax = panels[j]
        for r in rows:
            if r["mode"] != "observed" or not int(r["h"]):
                continue
            h = int(r["h"])
            leads = range(16, h+1, 16)
            ax.plot([l/20 for l in leads], [int(r[f"timely_{l}"])/int(r["failures"]) for l in leads],
                    marker="o", label=f"{h/20:g}s   ({int(r['false'])/int(r['successes']):.1%} false alarms)")
        ax.set(title=title, xlabel="Minimum warning lead (s)", xticks=[i*.8 for i in range(1,7)], ylim=(0,1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.2)
        ax.legend(fontsize=9, loc="upper right")
    axes[0,0].set_ylabel("All eligible windows · AP")
    axes[1,0].set_ylabel("Before onset, including successes · AP")
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Test ranking across three cutoff rules", weight="bold", fontsize=17)
    fig.text(.5,.927,"Solid lines show average precision. Dotted lines show positive prevalence. Models selected on observed validation AP.",ha="center",fontsize=10)
    fig.tight_layout(rect=(0,.05,1,.91))
    panels[0].set_ylabel("Fraction of all timed failures warned")
    alerts.suptitle("How often does the first alert arrive in time?", weight="bold", fontsize=17)
    alerts.text(.5,.90,"Each line uses its own forecast horizon. Alerts earlier than that horizon receive no credit. False alarms are per successful rollout.",ha="center",fontsize=10)
    alerts.tight_layout(rect=(0,0,1,.86))
    alarm_axes[0].set_ylabel("Successful rollouts with any false alert")
    deployment.suptitle("Censoring hides false alarms near task completion", weight="bold", fontsize=16)
    deployment.legend(*alarm_axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    deployment.tight_layout(rect=(0,.09,1,.96))
    for name, chart in (("support", fig), ("warnings", alerts), ("alarms", deployment)):
        chart.savefig(args.output/f"{name}.png", dpi=180)


if __name__ == "__main__":
    main()
