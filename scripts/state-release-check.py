"""Independent reconstruction of the locked physical evaluation from simulator files."""

import argparse, csv, hashlib, json
from collections import defaultdict
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
for key in ("output", "videos", "plan"):
    p.add_argument(key, type=Path)
a = p.parse_args()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


report = json.loads((a.output / "report.json").read_text())
assert report["seal"] == digest(a.plan)
path = a.output / "predictions.csv"
assert report["predictions_sha256"] == digest(path)
data = defaultdict(dict)
with path.open() as f:
    for r in csv.DictReader(f):
        e = r["episode_id"]
        s = int(r["scene_id"])
        t = int(r["cutoff_frame"])
        assert (
            170 <= s < 200
            and e.split("/")[1] == f"scene-{s:04d}"
            and int(r["target_frame"]) == t + 64
        )
        k = (s, e, t)
        assert k not in data[r["method"]]
        data[r["method"]][k] = [
            float(r[j]) for j in ("bx", "by", "bz", "gx", "gy", "gz", "drawer")
        ]
expected = {}
for s in range(170, 200):
    for j in range(5):
        rel = f"scene-{s:04d}/attempt-{j}"
        with np.load(a.videos / rel / "observables.npz") as z:
            state = np.c_[z["bowl_pos"], z["gripper_pos"], z["drawer_qpos"]] * 100
        for t in range(15, len(state) - 64, 16):
            expected[s, "task3-moderate/" + rel, t] = state[[t, t + 64]]
keys = sorted(expected)
assert len(keys) == report["pairs"] and all(sorted(v) == keys for v in data.values())
values = {k: np.asarray([v[j] for j in keys]) for k, v in data.items()}
true = np.array([expected[k] for k in keys])
np.testing.assert_array_equal(true[:, 0], values["control/current_truth"])
np.testing.assert_array_equal(true[:, 1], values["truth"])


def distances(a, b):
    d = a - b
    return np.column_stack(
        [np.sqrt((d[:, i:j] ** 2).sum(1)) for i, j in [(0, 3), (3, 6), (6, 7)]]
    )


motion = distances(true[:, 0], true[:, 1]) >= 2
loss = {}
for k, metrics in report["metrics"].items():
    present = k.endswith("/current")
    err = distances(values[k], true[:, 0 if present else 1])
    loss[k] = err.mean(1)
    np.testing.assert_allclose(err.mean(), metrics["mean"])
    for i, obj in enumerate(("bowl", "grip", "drawer")):
        np.testing.assert_allclose(err[:, i].mean(), metrics[obj])
        if not present:
            for mask, label in [
                (motion[:, i], "moving"),
                (~motion[:, i], "stationary"),
            ]:
                np.testing.assert_allclose(
                    err[mask, i].mean(), metrics[obj + "_" + label]
                )
                assert mask.sum() == metrics[obj + "_" + label + "_n"]
scene = np.array([s - 170 for s, e, t in keys])
counts = np.array(
    [
        np.bincount(x, minlength=30)
        for x in np.random.default_rng(20261209).integers(30, size=(2000, 30))
    ]
)
for key, result in report["contrasts"].items():
    if " vs " in key:
        left, right = key.split(" vs ")
    else:
        left, ref = key.rsplit("/", 1)
        right = left.rsplit("/", 1)[0] + "/" + ref
    d = loss[left] - loss[right]
    draws = (counts @ np.bincount(scene, weights=d)) / (counts @ np.bincount(scene))
    np.testing.assert_allclose(
        [d.mean(), *np.percentile(draws, [2.5, 97.5])], result, atol=1e-10
    )
print(
    "verified",
    len(keys),
    "pairs",
    len(loss),
    "methods",
    len(report["contrasts"]),
    "contrasts",
)
