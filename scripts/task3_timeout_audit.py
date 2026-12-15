"""Audit early timeout forecasts. Seal all selections only after validation checks."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from cv_final_project.task3_metrics import cutoff_metrics
from task3_matrix import variants


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_split(root, rows, split, freeze):
    labels = {}
    counts = {outcome: np.zeros(3, dtype=int) for outcome in (0, 1)}
    for row in rows:
        if row["split"].replace("validation", "val") != split:
            continue
        timeout = int(row["first_success_frame"] is None)
        if row["frames"] <= 192 or (timeout and row["frames"] != 521):
            raise ValueError("expected complete early observation and audited timeout")
        for frame in range(15, 192, 16):
            labels[row["episode_id"], frame] = timeout
        counts[timeout] += [min(12, row["frames"] // 16 - i) for i in (1, 2, 3)]
    print(split, "eligible", len(labels), "positive", sum(labels.values()), "future pairs", counts)
    if split == "train":
        if (len(labels), sum(labels.values())) != (8400, 2724):
            raise ValueError("training label totals changed")
        return None
    plan = read(root / "plan.json")
    hashes = {}
    for encoder, model, weight in variants():
        name = f"{encoder}-{model}-{weight}"
        fit = root / name
        selection = fit / "selection.json"
        selected = read(selection)
        config = selected["config"]
        if (config["target"] != "timeout" or config["selection"] != "maximum val_mean_ap"
                or config["git_commit"] != plan["git"] or config["manifest_hash"] != plan[encoder]["sha256"]
                or config["backbone"] != model or config["weight"] != weight
                or config["width"] != plan["widths"][model] or config["depth"] != 2
                or config["seed"] != 2026 or config["train_positives"] != 2724
                or config["train_negatives"] != 5676 or not np.isclose(config["pos_weight"] * 2724, 5676)):
            raise ValueError(f"configuration mismatch for {name}")
        if freeze and digest(fit / selected["checkpoint"]) != selected["checkpoint_hash"]:
            raise ValueError(f"checkpoint mismatch for {name}")
        hashes[name] = digest(selection)
        output = fit if split == "val" else root / f"{name}-test"
        windows, clock = [], []
        with (output / "predictions.csv").open() as stream:
            for r in csv.DictReader(stream):
                windows.append((r["episode_id"], int(r["cutoff_frame"]), int(r["label"]), float(r["score"])))
                clock.append(float(r["clock_score"]))
        if len(windows) != len(labels) or {(e, t): y for e, t, y, _ in windows} != labels:
            raise ValueError(f"inconsistent labels or cutoff coverage for {name}")
        thresholds = selected["thresholds"]["cutoffs"]
        cuts, chosen, summary = cutoff_metrics(windows, np.asarray(clock, dtype=np.float32),
                                               None if split == "val" else thresholds)
        if thresholds != chosen or cuts != read(output / "cutoffs.json"):
            raise ValueError(f"cutoff scores or thresholds differ for {name}")
        metrics = read(output / "metrics.json")
        if not np.isfinite(list(metrics.values())).all():
            raise ValueError(f"nonfinite results for {name}")
        for key, value in summary.items():
            np.testing.assert_allclose(value, metrics[key])
        np.testing.assert_allclose(summary["clock_mean_auroc"], 0.5)
        if weight:
            for i, total in enumerate(counts[0] + counts[1], start=1):
                if metrics[f"future_{i}_pairs"] != total:
                    raise ValueError("future mask count mismatch")
        if split == "val":
            with (fit / "history/version_0/metrics.csv").open() as stream:
                best = max(float(r["val_mean_ap"]) for r in csv.DictReader(stream) if r.get("val_mean_ap"))
            # CPU checkpoint replay can change ties relative to GPU selection.
            np.testing.assert_allclose(best, summary["mean_ap"], atol=0.001)
        print(name, summary["mean_ap"], summary["mean_auroc"])
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--freeze-selections", action="store_true")
    args = parser.parse_args()
    plan = read(args.output / "plan.json")
    if plan.get("target") != "timeout" or digest(args.manifest) != plan["vjepa"]["sha256"]:
        parser.error("expected the frozen timeout plan and video manifest")
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    verify_split(args.output, rows, "train", False)
    hashes = verify_split(args.output, rows, "val", args.freeze_selections)
    seal = args.output / "frozen-selections.json"
    if args.freeze_selections:
        with seal.open("x") as stream:
            json.dump(hashes, stream, sort_keys=True)
    elif hashes != read(seal):
        parser.error("selections changed after validation")
    else:
        verify_split(args.output, rows, "test", False)


if __name__ == "__main__":
    main()
