"""Cross-check validation refit predictions, support and intervals from flat exports."""

import argparse, csv, hashlib, json
from collections import defaultdict
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("root", type=Path)
a = p.parse_args()
values = defaultdict(dict)
for stem, report in [("predictions", "results"), ("refit", "refit")]:
    summary = json.loads((a.root / (report + ".json")).read_text())
    path = a.root / (stem + ".csv")
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest() == summary["predictions_sha256"]
    )
    for r in csv.DictReader(path.open()):
        t = int(r["cutoff_frame"])
        assert int(r["target_frame"]) == t + 64
        key = (int(r["scene_id"]), r["episode_id"], t)
        d = values[r["features"] + "/" + r["method"]]
        assert key not in d
        d[key] = [float(r[k]) for k in ("bx", "by", "bz", "gx", "gy", "gz", "drawer")]
keys = sorted(values["control/truth"])
assert len(keys) == 3471 and sorted({x[0] for x in keys}) == list(range(140, 170))
assert all(sorted(d) == keys for d in values.values())
z = {k: np.array([v[j] for j in keys]) for k, v in values.items()}


def err(k):
    d = z[k] - z["control/truth"]
    return np.column_stack(
        [np.sqrt((d[:, i:j] ** 2).sum(1)) for i, j in [(0, 3), (3, 6), (6, 7)]]
    )


moving = err("control/current_truth") >= 2
scenes = np.array([x[0] - 140 for x in keys])
counts = np.array(
    [
        np.bincount(x, minlength=30)
        for x in np.random.default_rng(20261209).integers(30, size=(2000, 30))
    ]
)
for k, r in summary["metrics"].items():
    errors = err(k)
    np.testing.assert_allclose(errors.mean(), r["mean"])
    for i, obj in enumerate(("bowl", "grip", "drawer")):
        np.testing.assert_allclose(errors[:, i].mean(), r[obj])
        for mask, label in [(moving[:, i], "moving"), (~moving[:, i], "stationary")]:
            np.testing.assert_allclose(errors[mask, i].mean(), r[obj + "_" + label])
            assert mask.sum() == r[obj + "_" + label + "_n"]
    for name, model in [("direct", "direct"), ("transfer", "forecast")]:
        delta = (errors - err(k.split("/")[0] + "/" + model)).mean(1)
        draws = (counts @ np.bincount(scenes, weights=delta)) / (
            counts @ np.bincount(scenes)
        )
        np.testing.assert_allclose(
            [delta.mean(), *np.percentile(draws, [2.5, 97.5])],
            summary["contrasts"][k + "/" + name],
            atol=1e-10,
        )
print("Verified validation refit metrics and contrasts")
