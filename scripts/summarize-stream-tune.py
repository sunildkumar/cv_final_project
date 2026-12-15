"""Verify saved validation probabilities, pair by scene and plot selected fit curves."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(sys.argv[1])
METHODS = ("current", "direct", "mlp", "guided", "cvae", "transformer")
NAMES = ("Current", "Direct spatial", "MLP", "Guided MLP", "CVAE", "Transformer")
SEEDS = (2026, 2027, 2028)


def read(path):
    return json.loads(path.read_text())


def scores(cm):
    tp = cm.diagonal(axis1=-2, axis2=-1)
    actual, predicted = cm.sum(-1), cm.sum(-2)
    f1 = 2 * tp / np.maximum(actual + predicted, 1)
    return np.stack((f1.mean(-1), (tp / np.maximum(actual, 1)).mean(-1),
                     tp[..., 1] / np.maximum(predicted[..., 1], 1),
                     tp[..., 1] / np.maximum(actual[..., 1], 1)), axis=-1)


def collect():
    matrices = {}
    reference = None
    for method in METHODS:
        folder = ROOT / (method + "-build")
        assert (folder / "finish").read_text().splitlines()[0] == "exit=0"
        print(method, read(folder / "results.json")["url"])
        for seed in SEEDS:
            result = read(folder / f"s{seed}.json")
            with np.load(folder / f"s{seed}.npz") as rows:
                ids = np.stack([rows[k] for k in ("row", "scene", "y")])
                if reference is None:
                    reference = ids
                np.testing.assert_array_equal(reference, ids)
                _, scene = np.unique(rows["scene"], return_inverse=True)
                assert scene.max() == 29 and len(np.unique(rows["row"])) == 1429
                for mode in (["standard"] if method in METHODS[:2] else ["standard", "oof"]):
                    p = rows[mode]
                    assert p.shape == (1429, 3) and (p >= 0).all()
                    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
                    cm = np.zeros((30, 3, 3), dtype=int)
                    np.add.at(cm, (scene, rows["y"], p.argmax(1)), 1)
                    saved = result[mode]["validation"]
                    keys = ("macro_f1", "balanced_accuracy", "failure_precision", "failure_recall")
                    np.testing.assert_allclose(scores(cm.sum(0)), [saved[k] for k in keys])
                    matrices.setdefault((method, mode), []).append(cm)
    return matrices


def summarize(matrices):
    draws = np.random.default_rng(2026).integers(30, size=(2000, 30))
    boots = {}
    for key, cms in matrices.items():
        values = scores(np.array(cms).sum(1)) * 100
        boots[key] = scores(np.array(cms)[:, draws].sum(2))[..., 0].mean(0) * 100
        print(*key, "seeds", values[:, 0].round(2), "means", values.mean(0).round(2))
        refs = [("current", "standard"), ("direct", "standard")]
        if key[1] == "oof":
            refs.append((key[0], "standard"))
        for ref in refs:
            if ref in boots and ref != key:
                print("  vs", ref[0], np.percentile(boots[key] - boots[ref], [2.5, 97.5]).round(2))


def guidance():
    """Compare selection criteria only on the inner tuning scenes."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1))
    metrics = ("val_mse", "val_oracle_kl", "val_macro_f1")
    for method, index in (("mlp", 0), ("guided", 6), ("guided", 7), ("guided", 0), ("guided", 5)):
        folder = ROOT / (method + "-build")
        history = [json.loads(s) for s in (folder / f"pred{index}.jsonl").read_text().splitlines()]
        assert len(history) == 20
        for ax, metric in zip(axes, metrics):
            if index != 5:
                weight = {0: "1", 6: "0.01", 7: "0.1"}[index] if method == "guided" else "0"
                color = {"0": "#142f56", "0.01": "#008576", "0.1": "#9670aa", "1": "#cc4d23"}[weight]
                ax.plot(range(1, 21), [r[metric] for r in history], label="β = " + weight,
                        lw=2, color=color)
            choose = max if metric == "val_macro_f1" else min
            row = choose(history, key=lambda r: r[metric])
            print(method, index, metric, row["epoch"],
                  *(round(row[k], 4) for k in ("val_mse", "val_oracle_kl", "val_macro_f1")))
    for ax, title in zip(axes, ("Embedding MSE ↓", "Guide KL (nats) ↓", "Frozen guide macro-F1 ↑")):
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlabel("Epoch")
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(top=.72, bottom=.15, left=.055, right=.98, wspace=.26)
    fig.text(.055, .91, "How much should the classifier guide the forecast?", fontsize=16, weight="bold")
    fig.text(.055, .84, "100 tuning scenes   /   2 s horizon   /   Same MLP   /   Seed 2026")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=4, frameon=False,
               bbox_to_anchor=(.99, .91))
    fig.savefig(ROOT / "guidance.png", dpi=110)


def curves():
    fig, axes = plt.subplots(3, 6, figsize=(15, 7), sharex=True, sharey="row")
    for col, (method, name) in enumerate(zip(METHODS, NAMES)):
        folder = ROOT / (method + "-build")
        choice = read(folder / "selection.json")
        axes[0, col].set_title(name, weight="bold")
        for i, (role, metric) in enumerate((("classifier", "loss"), ("classifier", "macro_f1"),
                                            ("predictor", "mse"))):
            ax = axes[i, col]
            if role not in choice:
                ax.set_axis_off()
                continue
            item = choice[role]
            history = [json.loads(s) for s in (folder / (item["tag"] + ".jsonl")).read_text().splitlines()]
            assert len(history) == 20
            ax.axvline(item["epoch"], color="#8995a5", ls=":", lw=1.4)
            for split, color in (("train", "#18649b"), ("val", "#ae4421")):
                vals = [r[split + "_" + metric] for r in history]
                ax.plot(range(1, 21), vals, lw=2, color=color, label=split)
            ax.set_xticks([1, 5, 10, 15, 20])
            ax.grid(axis="y", alpha=.2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelbottom=i == 2 or (i == 1 and col < 2))
    axes[0, 0].set_ylabel("Classifier weighted CE")
    axes[1, 0].set_ylabel("Classifier macro-F1")
    axes[2, 2].set_ylabel("Forecast MSE")
    axes[2, 2].tick_params(labelleft=True)
    fig.subplots_adjust(top=.84, bottom=.1, wspace=.18, hspace=.24, left=.06, right=.99)
    fig.text(.06, .94, "Two-second bottle forecasts   /   Selected configurations", fontsize=17, weight="bold")
    fig.text(.06, .89, "Blue = 600 training scenes     •     Rust = 100 tuning scenes     •     Dotted line = selected epoch     •     Seed 2026")
    fig.supxlabel("Epoch", y=.015)
    fig.savefig(ROOT / "fit.png", dpi=110)


if __name__ == "__main__":
    guidance()
    summarize(collect())
    curves()
