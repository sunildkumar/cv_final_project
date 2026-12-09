"""Common hidden-state contrasts for validation and the locked evaluation."""

import argparse, csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from .state_probes import COORDS, bootstrap, score
from .state_cache import read, require, digest


def contrasts(y, scene, values):
    out = {}
    for key, z in values.items():
        if not key.endswith(("/hidden", "/current_hidden")):
            continue
        arm, k, name = key.split("/")
        refs = ["one/" + k + "/direct"]
        if arm != "zero":
            refs += [
                "zero/" + k + "/" + name,
                arm + "/" + k + ("/refit" if name == "hidden" else "/concat"),
            ]
        for ref in refs:
            out[key + " vs " + ref] = bootstrap(y, z, values[ref], scene)
    return out


def validation(root, arms):
    data = defaultdict(dict)
    reports = {}
    for arm in arms:
        for stem, report in [("hidden", "hidden")] + (
            [] if arm == "zero" else [("predictions", "results"), ("refit", "refit")]
        ):
            source = root / arm / (stem + ".csv")
            meta = read(root / arm / (report + ".json"))
            require(digest(source) == meta["predictions_sha256"], source)
            with source.open() as f:
                for r in csv.DictReader(f):
                    t = int(r["cutoff_frame"])
                    idx = (int(r["scene_id"]), r["episode_id"], t)
                    key = arm + "/" + r["features"] + "/" + r["method"]
                    require(
                        idx not in data[key] and int(r["target_frame"]) == t + 64,
                        "support",
                    )
                    data[key][idx] = [float(r[k]) for k in COORDS]
                    if stem == "hidden":
                        reports[key] = meta["metrics"][
                            r["features"] + "/" + r["method"]
                        ]
    keys = sorted(data["one/control/truth"])
    require(
        len(keys) == 3471 and all(sorted(v) == keys for v in data.values()),
        "validation rows",
    )
    scene = np.array([k[0] for k in keys])
    values = {k: np.array([v[j] for j in keys]) for k, v in data.items()}
    y = values["one/control/truth"]
    for k, r in reports.items():
        actual = score(y, values[k], values["one/control/current_truth"])
        for metric, v in actual.items():
            np.testing.assert_allclose(r[metric], v)
    return contrasts(y, scene, values)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("arms", nargs="+")
    a = p.parse_args()
    print(json.dumps(validation(a.root, a.arms), indent=2))
