"""Plot paired validation estimates and classifier losses from the nine saved runs."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


METHODS = {
    "current": ("Global MLP", "#68758b", "current.jsonl"),
    "direct": ("Direct Transformer", "#ae5518", "direct-epochs.jsonl"),
    "transformer": ("Forecast Transformer", "#007b78", "transfer-epochs.jsonl"),
}


def history(path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    np.testing.assert_array_equal([r["epoch"] for r in records], np.arange(1, 21))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.root / "summary.json").read_text())
    seeds = summary["seeds"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#ccd5dd", "text.color": "#182c44"})
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    fig.subplots_adjust(left=.16, right=.95, top=.74, bottom=.16)
    fig.text(.035, .9, "Two-second event classification", fontsize=17, fontweight="bold")
    fig.text(.035, .825, "Validation macro-F1 (%)   /   1,429 windows from 30 scenes   /   Higher is better")
    curves, panels = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained", sharey=True)
    for j, (arm, (label, color, file)) in enumerate(METHODS.items()):
        data = summary["methods"][arm]
        scores = [data["per_seed"][str(seed)]["macro_f1"] for seed in seeds] + [data["mean"]["macro_f1"]]
        for i, score in enumerate(scores):
            ax.scatter(100 * score, i + (j - 1) * .19, color=color, s=75 if i == 3 else 42,
                       marker=["s", "^", "o"][j], label=label if not i else None, zorder=3)
        train, val = [], []
        for seed in seeds:
            folder = args.root / f"{arm}-{seed}"
            config = json.loads((folder / "config.json").read_text())
            if config["seed"] != seed or config["kind"] != arm:
                raise ValueError(f"run configuration differs in {folder}")
            result = json.loads((folder / "results.json").read_text())
            rows = history(folder / file)
            selected = int(np.argmax([r["validation"]["macro_f1"] for r in rows]))
            np.testing.assert_equal(selected + 1, result["fresh"]["best_epoch"])
            np.testing.assert_allclose(rows[selected]["validation"]["macro_f1"], data["per_seed"][str(seed)]["macro_f1"])
            if arm == "transformer":
                forecasts = history(folder / "epochs.jsonl")
                best = int(np.argmin([r["validation_mse"] for r in forecasts]))
                np.testing.assert_equal(best + 1, result["forecast"]["best_epoch"])
            train.append([r["train_weighted_loss"] for r in rows])
            val.append([r["validation"]["weighted_loss"] for r in rows])
        panel = panels[j]
        for series, split, c in [(train, "Train", "#007b78"), (val, "Validation", "#ae5518")]:
            panel.plot(range(1, 21), np.mean(series, axis=0), color=c, label=split, lw=2)
            panel.fill_between(range(1, 21), np.min(series, axis=0), np.max(series, axis=0), color=c, alpha=.12)
        panel.grid(axis="y", color="#e1e6ed")
        panel.set_title(label)
        panel.set_xticks([1, 5, 10, 15, 20])
    ax.set_yticks(range(4), [f"Seed {s}" for s in seeds] + ["Mean"])
    ax.set_ylim(3.5, -.5)
    ax.axhline(2.5, lw=1, color="#c0cbd8")
    ax.grid(axis="x", color="#e1e6ed")
    ax.tick_params(length=0, pad=7)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, .985), ncol=3, frameon=False)
    panels[0].legend(frameon=False)
    curves.suptitle("Classifier losses across three seeds   /   Mean and range", fontweight="bold")
    curves.supxlabel("Classifier epoch", fontsize=11)
    curves.supylabel("Weighted cross-entropy", fontsize=11)
    for chart, name in ((fig, "matched"), (curves, "losses")):
        for ext in ("png", "pdf"):
            chart.savefig(args.root / f"{name}.{ext}", dpi=145)


if __name__ == "__main__":
    main()
