"""Paired validation-scene bootstrap. Training seeds are fixed across resamples."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .scene_curves import permitted, require


def validation(manifest, labels):
    timing = {
        r["episode_id"]: r["onset_frame"]
        for r in permitted(labels)
        if r["split"] == "val"
    }
    rows = []
    for r in permitted(manifest):
        if r["split"] != "val":
            continue
        good = r["first_success_frame"] is not None
        onset = timing.get(r["episode_id"])
        if not good and onset is None:
            continue
        for t in range(15, r["frames"] - 1, 16):
            rows.append(
                (
                    r["scene_id"] - 140,
                    int(not good and t + 64 >= onset),
                    t + 64 < r["frames"],
                    good or t < onset,
                )
            )
    return np.asarray(rows).T


def bootstrap(y, scores, scenes, weights):
    order = np.argsort(-scores, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(order) - 1]
    results = []
    for group in np.array_split(weights, 20):
        w = group[:, scenes[order]]
        n = w.cumsum(1)[:, ends]
        tp = (w * y[order]).cumsum(1)[:, ends]
        precision = np.divide(tp, n, out=np.zeros_like(tp, dtype=float), where=n > 0)
        results.extend((np.diff(tp, axis=1, prepend=0) * precision).sum(1) / tp[:, -1])
    return np.asarray(results)


def summarize(root, manifest, labels, sizes):
    scene, y, valid, pre = validation(manifest, labels)
    require(len(scene) == 3907 and len(set(scene)) == 30, "fixed validation")
    draws = np.random.default_rng(781).multinomial(30, np.full(30, 1 / 30), size=2000)
    weights = np.vstack([np.ones(30, dtype=int), draws])
    rows = []
    for arm in ("linear", "mlp"):
        previous = {}
        for n in sizes:
            scores = []
            for seed in (2026, 2027, 2028):
                path = root / f"{arm}-{n}-{seed}"
                record = json.loads((path / "best.json").read_text())
                scores.append(np.load(path / "validation.npy"))
                rows.append(
                    dict(
                        arm=arm,
                        n=n,
                        seed=seed,
                        url=record["url"],
                        epoch=record["epoch"],
                        **{
                            k: v
                            for k, v in record.items()
                            if k.startswith(("train_", "val_"))
                        },
                    )
                )
            for mode, mask in (("observed", pre & valid), ("active", pre)):
                m = mask.astype(bool)
                values = np.stack(
                    [bootstrap(y[m], s[m], scene[m], weights) for s in scores]
                )
                key = "val_pre_ap" if mode == "observed" else "val_active_pre_ap"
                np.testing.assert_allclose(
                    values[:, 0], [r[key] for r in rows[-3:]], atol=1e-10
                )
                means = values.mean(0)
                msg = [
                    arm,
                    n,
                    mode,
                    "AP",
                    round(means[0], 5),
                    "seed SD",
                    round(values[:, 0].std(ddof=1), 5),
                ]
                if mode in previous:
                    delta = means - previous[mode]
                    msg.extend(
                        [
                            "delta",
                            round(delta[0], 5),
                            "95% paired scene interval",
                            np.round(
                                np.quantile(delta[1:], [0.025, 0.975]), 5
                            ).tolist(),
                        ]
                    )
                print(*msg, flush=True)
                previous[mode] = means
    with (root / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "manifest", "labels"):
        p.add_argument(key, type=Path)
    p.add_argument("--sizes", type=int, nargs="+", default=[35, 70, 140])
    a = p.parse_args()
    summarize(a.root, a.manifest, a.labels, a.sizes)
