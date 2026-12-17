"""Render the validation warnings and embedding-error figures."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

COLORS = {"clock": "#5d6470", "current": "#146b9c", "forecast": "#b74728"}


def warnings(source, dest):
    result = json.loads((source / "warnings.json").read_text())
    fig, ax = plt.subplots(figsize=(5.6, 3.7), layout="constrained")
    for name, data in result["arms"].items():
        curve = data["curve"]
        ax.plot(np.array(curve["false_alarm"]) * 100, np.array(curve["timely"]) * 100,
                marker=".", markersize=4 if name == "clock" else 2,
                linestyle="none" if name == "clock" else "-", color=COLORS[name],
                label=name.capitalize())
        point = data["operating_points"]["0.1"]
        x = point["false_alarm"]["value"] * 100
        y = point["timely"]["value"] * 100
        lo, hi = np.array(point["timely"]["ci95"]) * 100
        ax.errorbar(x, y, yerr=[[y-lo], [hi-y]], fmt="o", color=COLORS[name], capsize=2)
    ax.axvline(10, ls=":", color="#999999", linewidth=1)
    ax.set(xlabel="Successful attempts with false alerts (%)",
           ylabel="Confirmed failures warned within 2 s (%)", xlim=(-2, 102), ylim=(-2, 102))
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.18)
    fig.savefig(dest / "warning-curves.pdf")
    fig.savefig(dest / "warning-curves.png", dpi=160)
    plt.close(fig)


def embedding(source, dest):
    result = json.loads((source / "errors.json").read_text())
    axes = (("forecast_mse", "Standardized global MSE"),
            ("forecast_projected", "Projected MSE per axis"))
    series = (("forecast", "Deployable forecast", "#146b9c"),
              ("fixed", "Fixed head on predicted future", "#b74728"),
              ("actual", "Fixed head on actual future", "#5d6470"))
    fig, plots = plt.subplots(2, 2, figsize=(8, 5.7), layout="constrained", sharey="row")
    for col, (axis, title) in enumerate(axes):
        bins = result[axis]["strata"]["all"]["quartiles"]
        for row, (suffix, scale, label) in enumerate((
            ("", 100, "Window accuracy (%)"), ("_margin", 1, "True-class logit margin"),
        )):
            ax = plots[row, col]
            for idx, (name, legend, color) in enumerate(series):
                data = [entry[name + suffix] for entry in bins]
                y = np.array([value["value"] for value in data]) * scale
                lo, hi = np.asarray([value["ci95"] for value in data]).T * scale
                x = np.arange(1, 5) + (idx - 1) * .08
                ax.errorbar(x, y, yerr=[y-lo, hi-y], marker="o", markersize=3, linewidth=1,
                            capsize=2, label=legend, color=color)
            ax.set(xticks=range(1, 5))
            if col == 0:
                ax.set_ylabel(label)
            ax.grid(axis="y", alpha=.18)
            if row == 0:
                ax.set_title(title)
            else:
                ax.set_xlabel("Error quartile (low to high)")
    handles, labels = plots[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", frameon=False, ncols=3, fontsize=8)
    fig.savefig(dest / "embedding-error.pdf")
    fig.savefig(dest / "embedding-error.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    warnings(args.source, args.output)
    embedding(args.source, args.output)


if __name__ == "__main__":
    main()
