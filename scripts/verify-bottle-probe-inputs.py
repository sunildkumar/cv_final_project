"""Check the emitted CPU probe inputs against every original development key."""

import argparse
import json
from pathlib import Path

import numpy as np

from cv_final_project.bottle_scale_data import OLD_DEVELOPMENT_PLAN
from cv_final_project.bottle_spatial_probes import CLASSES, load_cache
from cv_final_project.video.bottle_oracle_cache import _sha256


def verify(plan, output):
    audit = json.loads((output / "audit.json").read_text())
    path = output / "aligned.npz"
    if (_sha256(path) != audit["sha256"] or _sha256(plan) != OLD_DEVELOPMENT_PLAN
            or audit["identity"]["plan_sha256"] != OLD_DEVELOPMENT_PLAN):
        raise ValueError("unverified cache or plan")
    rows = json.loads(plan.read_text())["episodes"]
    expected = {(r["split"], r["group_id"], r["episode_id"], r["current_ends"][i])
                for r in rows for i in r["dense_indices"]}
    data = load_cache(path)
    actual = set(zip(data["split"], data["group_id"], data["episode_id"],
                     data["frame"], strict=True))
    if actual != expected or len(expected) != len(data["frame"]):
        raise ValueError("duplicate or mismatched rows")
    for split, size in (("train", 140), ("validation", 30)):
        selected = data["split"] == split
        if len(set(data["group_id"][selected])) != size:
            raise ValueError("unexpected scene coverage")
        for key in CLASSES:
            n = int(data[key][selected].sum())
            if n != audit["counts"][split][key]:
                raise ValueError("class count mismatch")
            print(split, key, n, "of", selected.sum())
    print("Verified", len(expected), "windows", audit["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.plan, args.output)
