"""Verify paired selections and summarize validation changes with scene resampling."""

import argparse
import csv
import json
from pathlib import Path
import random

import numpy as np

from .physical_data import GROUPS, load, metrics
from .physical_train import normalization
from .raw_train import read, save
from .video.collection import digest


def intervals(records, direct, auxiliary):
    """Resample scenes together, retaining all windows and their motion strata."""
    scene_ids, groups = np.unique([r["scene_id"] for r in records], return_inverse=True)
    n = len(scene_ids)
    draws = np.random.default_rng(2026).multinomial(n, np.full(n, 1 / n), size=2000)
    future = np.array([r["future_cm"] for r in records])
    current = np.array([r["current_cm"] for r in records])
    result, differences = {}, []

    def summarize(name, delta, mask):
        counts = np.bincount(groups[mask], minlength=n)
        totals = np.bincount(groups[mask], weights=delta[mask], minlength=n)
        denominator = draws @ counts
        valid = denominator > 0
        if not valid.any():
            return
        values = (draws[valid] @ totals) / denominator[valid]
        result[name] = dict(windows=int(mask.sum()), draws=int(valid.sum()), delta_cm=float(delta[mask].mean()),
                            interval_cm=np.quantile(values, [.025, .975]).tolist())

    all_rows = np.ones(len(records), dtype=bool)
    for name, s in GROUPS.items():
        def distance(x):
            return np.linalg.norm(x[:, s] - future[:, s], axis=1)

        delta = distance(auxiliary) - distance(direct)
        differences.append(delta)
        moving = distance(current) >= 2.
        summarize(name, delta, all_rows)
        summarize(name + "_moving", delta, moving)
        summarize(name + "_stationary", delta, ~moving)
    summarize("mean", np.mean(differences, axis=0), all_rows)
    return result


def ridge_predictions(path, records, features, method):
    with path.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["features"] == features and r["method"] == method]
    by_key = {(r["episode_id"], int(r["scene_id"]), int(r["cutoff_frame"]), int(r["target_frame"])): r
              for r in rows}
    expected = [(r["episode_id"], r["scene_id"], r["cutoff_frame"], r["cutoff_frame"] + 64) for r in records]
    if len(rows) != len(expected) or set(by_key) != set(expected):
        raise ValueError("ridge support mismatch")
    values = np.asarray([[float(by_key[k][name]) for name in ("bx", "by", "bz", "gx", "gy", "gz", "drawer")]
                         for k in expected])
    if not np.isfinite(values).all():
        raise ValueError("nonfinite ridge predictions")
    return values


def verify(root, ridge=None):
    configs = [read(root / arm / "config.json") for arm in ("direct", "aux")]
    first = configs[0]
    if [c["arm"] for c in configs] != ["direct", "aux"]:
        raise ValueError("wrong pair")
    varying = {"arm", "parameters", "output"}
    if any(first[k] != configs[1][k] for k in first.keys() - varying):
        raise ValueError("unmatched configuration or initialization")
    for key in ("states", "manifest"):
        if digest(Path(first[key])) != first[key + "_sha256"]:
            raise ValueError("changed inputs")
    _, records = load(first["manifest"], Path(first["states"]))
    train = [r for r in records if r["split"] == "train"]
    expected_scale = normalization(train)
    np.testing.assert_array_equal(expected_scale, [first["train_mean_cm"], first["train_std_cm"]])
    split = "train" if first["tiny"] else "val"
    selected = (random.Random(first["seed"]).sample(train, 64) if first["tiny"] else
                [r for r in records if r["split"] == split])
    histories, predictions, results = [], [], {}
    for arm in ("direct", "aux"):
        fit = root / arm
        history = list(map(json.loads, (fit / "metrics.jsonl").read_text().splitlines()))
        histories.append(history)
        best = min(history, key=lambda row: row[split + "_mean_cm"])
        if [r["epoch"] for r in history] != list(range(1, len(history) + 1)):
            raise ValueError("noncontiguous history")
        stop = first["epochs"]
        if not first["tiny"]:
            running = history[0]
            for row in history:
                if row[split + "_mean_cm"] < running[split + "_mean_cm"]:
                    running = row
                if row["epoch"] - running["epoch"] >= first["patience"]:
                    stop = row["epoch"]
                    break
        if len(history) != stop:
            raise ValueError("incomplete or overrun history")
        seal = read(fit / "selection.json")
        for field, name in (("config", "config.json"), ("predictions", "predictions.csv"), ("checkpoint", "best.pt")):
            if seal[field] != digest(fit / name):
                raise ValueError("selection artifact changed")
        if (seal["epoch"] != best["epoch"] or seal["mean_cm"] != best[split + "_mean_cm"]
                or read(fit / "best.json") != {k: v for k, v in best.items() if k not in ("order_sha256", "rng_sha256")}
                or read(fit / "last.json")["epoch"] != len(history)):
            raise ValueError("invalid checkpoint selection")
        with (fit / "predictions.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        if [(r["episode_id"], int(r["cutoff_frame"])) for r in rows] != [
                (r["episode_id"], r["cutoff_frame"]) for r in selected]:
            raise ValueError("prediction support mismatch")
        values = np.asarray([[float(r[f"pred_cm_{j}"]) for j in range(7)] for r in rows])
        predictions.append(values)
        scores = metrics(values, selected)
        for name, value in scores.items():
            np.testing.assert_allclose(value, best[split + "_" + name], rtol=1e-9)
        results[arm] = dict(epoch=best["epoch"], total=len(history), scores=scores)
    for left, right in zip(*histories):
        if any(left[k] != right[k] for k in ("order_sha256", "rng_sha256")):
            raise ValueError("mismatched order or dropout RNG")
    results["copy"] = metrics(np.asarray([r["current_cm"] for r in selected]), selected)
    if not first["tiny"]:
        results["aux_minus_direct"] = intervals(selected, *predictions)
    if ridge:
        if first["tiny"]:
            raise ValueError("ridge comparison requires validation")
        for method, key in (("truth", "future_cm"), ("current_truth", "current_cm")):
            np.testing.assert_allclose(ridge_predictions(ridge, selected, "control", method),
                                       [r[key] for r in selected], atol=1e-5)
        results["ridge_sha256"] = digest(ridge)
        for features in ("pooled", "grid"):
            values = ridge_predictions(ridge, selected, features, "direct")
            results[features + "_ridge"] = metrics(values, selected)
            for arm, prediction in zip(("direct", "aux"), predictions, strict=True):
                results[arm + "_minus_" + features + "_ridge"] = intervals(selected, values, prediction)
    return results


def write_seal(root, audit, path):
    config = read(root / "direct/config.json")
    if config["tiny"]:
        raise ValueError("qualification is not a validation selection")
    fields = ("git", "manifest_sha256", "states_sha256", "lock_sha256", "windows", "selection",
              "seed", "shared_sha256", "train_mean_cm", "train_std_cm", "horizon_frames")
    result = {k: config[k] for k in fields}
    result.update(scope="physical train/validation only", audit_sha256=digest(audit))
    for arm in ("direct", "aux"):
        fit = root / arm
        result[arm] = dict(**read(fit / "selection.json"), history_sha256=digest(fit / "metrics.jsonl"),
                           selection_sha256=digest(fit / "selection.json"))
    with path.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
    print(digest(path), path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ridge", type=Path)
    parser.add_argument("--seal", type=Path)
    args = parser.parse_args()
    save(args.output, verify(args.root, args.ridge))
    if args.seal:
        write_seal(args.root, args.output, args.seal)


if __name__ == "__main__":
    main()
