"""Replay primary point estimates and paired validation-scene bootstrap intervals."""

import argparse
import json
from pathlib import Path

import numpy as np


def check(root):
    results = json.loads((root / "results.json").read_text())
    arms = {"baseline": results["baseline"], **results["arms"]}
    key = results["config"]["primary_metric"]
    with np.load(root / "validation_predictions.npz") as data:
        scenes = data["group_id"]
        unique, index = np.unique(scenes, return_inverse=True)
        if len(unique) != 30 or len(index) != 1485 or set(data["split"]) != {"validation"}:
            raise ValueError("unexpected validation membership")
        if len(set(zip(data["episode_id"], data["frame"], strict=True))) != len(index):
            raise ValueError("duplicate validation rows")
        draws = np.random.default_rng(2026).integers(len(unique), size=(2000, len(unique)))
        sizes = np.bincount(index)[draws].sum(1)
        references = {}
        for name, report in arms.items():
            delta = data[f"{name}_object_pos"] - data["truth_object_pos"]
            errors = np.linalg.norm(delta.astype(np.float64), axis=1) * 100
            np.testing.assert_allclose(errors.mean(), report["validation"][key], rtol=1e-6)
            totals = np.bincount(index, weights=errors)
            references[name] = totals[draws].sum(1) / sizes
    for name, est in references.items():
        interval = np.quantile(est, [.025, .975])
        print(name, round(arms[name]["validation"][key], 3), interval.round(3))
        if name.startswith(("flattened-", "attention-")):
            paired = est - references["pooled-" + name.split("-")[1]]
            print("  delta vs matched pooled", np.quantile(paired, [.025, .975]).round(3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    check(parser.parse_args().root)
