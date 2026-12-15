"""Check the Task 3 monitor exports and seal validation choices before testing."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from cv_final_project.task3_data import inventory
from cv_final_project.task3_monitor import alert_threshold, forecast_metrics, monitor_metrics, monitor_rows
from task3_matrix import variants


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_data(rows, split, horizon=None):
    labels, onsets = {}, {}
    counts, positives = Counter(), Counter()
    for row in rows:
        if row["split"] != split:
            continue
        episode = row["episode_id"]
        onset = row["onset"]
        onsets[episode] = onset
        for frame in range(15, row["frames"] - 1, 16):
            target = frame + (horizon or 0)
            if target >= row["frames"]:
                continue
            label = int(onset is not None and target / 20 >= onset)
            labels[episode, frame] = label
            counts[frame] += 1
            positives[frame] += label
    print(split, "episodes", len(onsets), "timed failures", sum(v is not None for v in onsets.values()),
          "windows", len(labels), "positive", sum(labels.values()))
    return labels, onsets, counts, positives


def check_static(windows, threshold):
    first = {}
    for episode, _, _, score in windows:
        # The reset logit is broadcast once. Vectorized float32 sigmoid on the
        # flattened valid rows can round a final scalar lane differently.
        reference = first.setdefault(episode, score)
        if (abs(reference - score) > np.finfo(np.float32).eps
                or (reference >= threshold) != (score >= threshold)):
            raise ValueError("reset score or alarm changed within episode")


def audit_split(output, expected, onsets, clock, thresholds, *, validation, horizon=None):
    with (output / "predictions.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    windows = [(r["episode_id"], int(r["cutoff_frame"]), int(r["label"]), float(r["score"])) for r in rows]
    if len(windows) != len(expected) or {(e, f): y for e, f, y, _ in windows} != expected:
        raise ValueError(f"forecast label or cutoff mismatch in {output}")
    if output.name.startswith("reset-"):
        check_static(windows, thresholds["model"])
    baseline = [float(r["clock_score"]) for r in rows]
    np.testing.assert_allclose(baseline, [clock.get(frame, 0.5) for _, frame, _, _ in windows], atol=1e-7)
    metrics = read(output / "metrics.json")
    if not np.isfinite(list(metrics.values())).all():
        raise ValueError(f"nonfinite values in {output}")
    for source, scores in (("model", [w[-1] for w in windows]), ("clock", baseline)):
        threshold = thresholds[source]
        if validation and alert_threshold(windows, scores, onsets) != threshold:
            raise ValueError(f"validation threshold mismatch in {output}")
        args = windows, scores, onsets, threshold
        summary, events, matched = monitor_metrics(*args) if horizon is None else forecast_metrics(*args, horizon)
        if validation and summary["success_false_alarm_rate"] > 0.05:
            raise ValueError(f"validation false alarm budget exceeded in {output}")
        if events != read(output / "alerts.json")[source] or matched != read(output / "matched_times.json")[source]:
            raise ValueError(f"rollout or matched-time metrics mismatch in {output}")
        prefix = "" if source == "model" else "clock_"
        for key, value in summary.items():
            np.testing.assert_allclose(value, metrics[prefix + key])
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("labels", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-selections", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    plan = read(args.output / "plan.json")
    if (plan.get("target") != "monitor" or plan["monitor_smoke"] != args.smoke
            or digest(args.manifest) != plan["vjepa"]["sha256"]
            or digest(args.labels) != plan["labels_sha256"]):
        parser.error("expected the frozen video manifest and monitor annotations")
    rows = monitor_rows(inventory(args.manifest), args.labels, smoke=args.smoke)
    horizon = plan.get("horizon_frames")
    labels, _, counts, positives = split_data(rows, "train", horizon)
    clock = {frame: (positives[frame] + 1) / (n + 2) for frame, n in counts.items()}
    expected, onsets, _, _ = split_data(rows, "val", horizon)
    hashes = {}
    for encoder, model, weight in variants(plan.get("reset_mode", "off"), horizon):
        name = f"{encoder}-{model}-{weight}"
        fit = args.output / name
        selection = fit / "selection.json"
        selected = read(selection)
        config = selected["config"]
        if horizon is not None:
            offsets = [horizon // 16] if horizon else []
            if (config.get("horizon_frames") != horizon or config["future_offsets"] != offsets
                    or config["model"]["num_future_offsets"] != (1 if weight else 0)):
                raise ValueError(f"horizon or auxiliary mismatch for {name}")
        if (config["target"] != "monitor" or config["selection"] != "maximum val_ap"
                or config["git_commit"] != plan["git"] or config["manifest_hash"] != plan[encoder]["sha256"]
                or config["labels_sha256"] != plan["labels_sha256"] or config["monitor_smoke"] != args.smoke
                or config["backbone"] != model or config["weight"] != weight
                or config["width"] != plan["widths"][model] or config["depth"] != 2
                or config["seed"] != 2026 or config["train_positives"] != sum(labels.values())
                or config["train_negatives"] != len(labels) - sum(labels.values())):
            raise ValueError(f"configuration mismatch for {name}")
        if digest(fit / selected["checkpoint"]) != selected["checkpoint_hash"]:
            raise ValueError(f"checkpoint mismatch for {name}")
        hashes[name] = digest(selection)
        metrics = audit_split(fit, expected, onsets, clock, selected["thresholds"], validation=True, horizon=horizon)
        with (fit / "history/version_0/metrics.csv").open() as stream:
            best = max(float(r["val_ap"]) for r in csv.DictReader(stream) if r.get("val_ap"))
        # Replaying on CPU can move nearly tied scores relative to GPU validation.
        np.testing.assert_allclose(best, metrics["ap"], atol=0.001)
        print(name, "val AP", metrics["ap"])
    if args.smoke:
        return
    seal = args.output / "frozen-selections.json"
    if args.freeze_selections:
        with seal.open("x") as stream:
            json.dump(hashes, stream, sort_keys=True)
        return
    if hashes != read(seal):
        parser.error("selection hashes changed after validation")
    expected, onsets, _, _ = split_data(rows, "test", horizon)
    for name in hashes:
        selected = read(args.output / name / "selection.json")
        output = args.output / f"{name}-test"
        metrics = audit_split(output, expected, onsets, clock, selected["thresholds"], validation=False, horizon=horizon)
        print(name, "test AP", metrics["ap"])


if __name__ == "__main__":
    main()
