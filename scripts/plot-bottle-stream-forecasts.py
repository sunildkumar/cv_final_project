"""Replay row-level scores and plot the paired development comparison."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

METHODS = {"mlp": "Residual MLP", "transformer": "Spatial Transformer",
           "cvae": "CVAE mean", "guided": "Oracle-guided MLP", "grid": "Direct grid MLP"}


def metrics(y, pred):
    cm = np.bincount(3 * y + pred, minlength=9).reshape(3, 3)
    f1 = (2 * cm.diagonal() / (cm.sum(1) + cm.sum(0))).mean()
    return cm, f1


def history(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    np.testing.assert_array_equal([r["epoch"] for r in rows], np.arange(1, 21))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    with np.load(args.pilot / "fit-validation-predictions.npz") as f:
        ref = dict(f)
    y = ref["target"]
    baseline = metrics(y, ref["D4_prediction"])[1]
    oracle = metrics(y, ref["D7_prediction"])[1]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#ccd5dd", "text.color": "#182c44"})
    fig, ax = plt.subplots(figsize=(9, 4.6))
    fig.subplots_adjust(left=.245, bottom=.24, top=.76, right=.955)
    fig.text(.025, .91, "Does a forecast improve event classification?", fontsize=17, weight="bold")
    fig.text(.025, .83, f"Current clip alone   {baseline:.1%} macro-F1      /      With real future   {oracle:.1%}      /      2 s horizon")
    ax.axvline(0, color="#566477", lw=1, linestyle="--")
    ax.grid(axis="x", color="#e1e6ed", lw=.7)
    ax.set_axisbelow(True)
    curves, panels = plt.subplots(2, 2, figsize=(9, 5.8), sharex=True, sharey=True, layout="constrained")
    for i, (key, label) in enumerate(METHODS.items()):
        d = args.runs / key
        stats = json.loads((d / "results.json").read_text())
        with np.load(d / "validation.npz") as pred:
            for field in ("row", "target", "scene"):
                np.testing.assert_array_equal(pred[field], ref[field])
            for mode, item in stats["comparison"].items():
                cm, score = metrics(y, pred[mode])
                np.testing.assert_array_equal(cm, stats[mode]["validation"]["confusion"])
                np.testing.assert_allclose(score - baseline, item["delta"])
                print(key, mode, round(100 * score, 3), "failure TP", cm[1, 1], "FP", cm[:, 1].sum()-cm[1, 1])
        item = stats["comparison"]["fresh"]
        low, high = np.array(item["bounds"]) * 100
        delta = item["delta"] * 100
        color = "#007c79" if key != "grid" else "#67748b"
        ax.plot([low, high], [i, i], color=color, lw=2.5, solid_capstyle="round")
        ax.scatter(delta, i, s=72, color=color, edgecolor="white", zorder=3)
        ax.text(high+.15, i, f"{delta:+.2f}", va="center", color=color, weight="bold")
        rows = history(d / ("grid.jsonl" if key == "grid" else "transfer-epochs.jsonl"))
        best = stats["fresh"]["best_epoch"]
        assert best == 1 + np.argmax([r["validation"]["macro_f1"] for r in rows])
        if key == "grid":
            continue
        forecasts = history(d / "epochs.jsonl")
        assert 1 + np.argmin([r["validation_mse"] for r in forecasts]) == stats["forecast"]["best_epoch"]
        panel = panels.flat[i]
        for vals, name, c in [( [r["train_weighted_loss"] for r in rows], "Train", "#007c79"),
                               ( [r["validation"]["weighted_loss"] for r in rows], "Validation", "#bd5319")]:
            panel.plot(range(1, 21), vals, color=c, label=name, lw=2)
        panel.axvline(best, ls=":", color="#667688", label="Selected epoch")
        panel.grid(axis="y", color="#e1e6ed")
        panel.set_title(label, loc="left")
        panel.set_xticks([1, 5, 10, 15, 20])
    panels[0, 0].legend(frameon=False, fontsize=8)
    curves.supxlabel("Classifier epoch", fontsize=11)
    curves.supylabel("Class-weighted cross-entropy", fontsize=11)
    curves.suptitle("Training a classifier on current and predicted features", weight="bold")
    ax.set_yticks(range(len(METHODS)), METHODS.values())
    ax.set_ylim(len(METHODS)-.45, -.55)
    ax.set_xlim(-4.25, 4.25)
    ax.tick_params(length=0, pad=7)
    ax.set_xlabel("Change from current-only macro-F1 (percentage points)", labelpad=8)
    fig.text(.025, .03, "Dots show validation estimates. Lines show paired 95% bootstrap intervals across 30 scenes. Single seed.", fontsize=9)
    for chart, name in ((fig, "comparison"), (curves, "classifier-loss")):
        for extension in ("pdf", "png"):
            chart.savefig(args.runs / f"{name}.{extension}", dpi=160)


if __name__ == "__main__":
    main()
