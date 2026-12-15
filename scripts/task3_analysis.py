"""Verify Task 3 predictions and bootstrap paired differences by initial scene."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from cv_final_project.libero_train import average_precision
from cv_final_project.task3_metrics import classification, select_threshold
from task3_matrix import variants


def expected_windows(manifest, split):
    """Reconstruct eligibility directly in integer frame units."""
    windows = {}
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        assigned = "val" if row["split"] == "validation" else row["split"]
        if assigned != split:
            continue
        success = row["first_success_frame"]
        for cutoff in range(15, row["frames"], 16):
            if success is not None and cutoff >= success:
                break
            positive = success is not None and success <= cutoff + 60
            if positive or cutoff + 60 < row["frames"]:
                windows[row["episode_id"], cutoff] = (row["scene_id"], int(positive))
    return windows


def checked_scores(root, manifest, split):
    expected = expected_windows(manifest, split)
    scenes, labels = map(np.asarray, zip(*expected.values()))
    scores = {}
    for encoder, model, weight in variants():
        name = f"{encoder}-{model}-{weight}"
        fit = root / name
        output = fit if split == "val" else root / f"{name}-test"
        selected = json.loads((fit / "selection.json").read_text())
        metrics = json.loads((output / "metrics.json").read_text())
        if not np.isfinite(list(metrics.values())).all():
            raise ValueError(f"nonfinite metric for {name}")
        with (output / "predictions.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        predictions = {(r["episode_id"], int(r["cutoff_frame"])): r for r in rows}
        if len(rows) != len(expected) or predictions.keys() != expected.keys():
            raise ValueError(f"window mismatch for {name}")
        observed = [int(predictions[k]["label"]) for k in expected]
        np.testing.assert_array_equal(labels, observed)
        for source, field, prefix, key in (("model", "score", "", name),
                                            ("clock", "clock_score", "clock_", "clock")):
            # CSV clock values use NumPy's shortest float32 round-trip spelling.
            dtype = np.float32 if source == "clock" else np.float64
            values = np.array([predictions[k][field] for k in expected], dtype=dtype)
            if key in scores:
                np.testing.assert_array_equal(values, scores[key])
            scores[key] = values
            threshold = selected["thresholds"][source]
            if split == "val":
                np.testing.assert_allclose(select_threshold(labels, values), threshold)
            for metric, value in classification(labels, values, threshold).items():
                np.testing.assert_allclose(metrics[prefix + metric], value)
        if weight:
            for horizon in (1, 2, 3):
                prefix = f"future_{horizon}_"
                skill = 1 - metrics[prefix + "mse"] / metrics[prefix + "persistence_mse"]
                np.testing.assert_allclose(skill, metrics[prefix + "skill"])
    return scenes, labels, scores


def contrasts():
    yield "vjepa-mlp-0", "dino-mlp-0"
    yield "vjepa-mlp-0", "clock"
    for model in ("mlp", "rnn", "gru", "transformer"):
        yield f"vjepa-{model}-1", f"vjepa-{model}-0"
        if model != "mlp":
            for weight in (0, 1):
                yield f"vjepa-{model}-{weight}", f"vjepa-mlp-{weight}"


def bootstrap(scenes, labels, scores, *, seed=2026, draws=2000):
    """Pair all models on the same resampled scenes, keeping every attempt and clip."""
    groups = [np.flatnonzero(scenes == scene) for scene in np.unique(scenes)]
    rng = np.random.default_rng(seed)
    estimates = {key: average_precision(labels, values) for key, values in scores.items()}
    differences = {pair: [] for pair in contrasts()}
    for _ in range(draws):
        indices = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if not labels[indices].any():
            continue
        ap = {k: average_precision(labels[indices], v[indices]) for k, v in scores.items()}
        for (a, b), samples in differences.items():
            samples.append(ap[a] - ap[b])
    return [{"model": a, "reference": b, "delta_ap": estimates[a] - estimates[b],
             "draws": len(samples), "interval": np.quantile(samples, [.025, .975]).tolist()}
            for (a, b), samples in differences.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--freeze-selections", action="store_true",
                        help="Verify checkpoints and record their selection hashes before testing.")
    args = parser.parse_args()
    plan = json.loads((args.output / "plan.json").read_text())
    if plan.get("target", "completion") != "completion":
        parser.error("use the audit script for the selected target")
    if hashlib.sha256(args.manifest.read_bytes()).hexdigest() != plan["vjepa"]["sha256"]:
        raise ValueError("expected the frozen video manifest")
    seal = args.output / "frozen-selections.json"
    if args.freeze_selections:
        hashes = {}
        for encoder, model, weight in variants():
            name = f"{encoder}-{model}-{weight}"
            selection = args.output / name / "selection.json"
            selected = json.loads(selection.read_text())
            checkpoint = selection.parent / selected["checkpoint"]
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != selected["checkpoint_hash"]:
                raise ValueError(f"checkpoint mismatch for {name}")
            hashes[name] = hashlib.sha256(selection.read_bytes()).hexdigest()
        with seal.open("x") as stream:
            json.dump(hashes, stream, sort_keys=True)
    frozen = json.loads(seal.read_text())
    for encoder, model, weight in variants():
        name = f"{encoder}-{model}-{weight}"
        selection = args.output / name / "selection.json"
        if hashlib.sha256(selection.read_bytes()).hexdigest() != frozen[name]:
            raise ValueError(f"changed selection for {name}")
    report = {}
    for split in (["val"] if args.validation_only or args.freeze_selections else ["val", "test"]):
        scenes, labels, scores = checked_scores(args.output, args.manifest, split)
        report[split] = dict(scenes=len(np.unique(scenes)), windows=len(labels),
                             positives=int(labels.sum()),
                             ap={k: average_precision(labels, v) for k, v in scores.items()})
        if split == "test":
            report[split]["contrasts"] = bootstrap(scenes, labels, scores)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
