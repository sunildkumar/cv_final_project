#!/usr/bin/env python3
"""Score finished Qwen ledgers with the archived matched control predictions."""

import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np


CLASSES = ("continue", "fail", "complete")
LABEL_TOKENS = {"continue": 9252, "fail": 17854, "complete": 14311}
EOS_TOKEN = 248046
REVISIONS = {
    "0.8B": "2fc06364715b967f1860aea9cf38778875588b17",
    "2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
    "4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "27B": "81a287ca484a5e71148f5beb7f367bb5286d70f9",
}
RENDERED_PROMPTS = {
    "video": "9d1ba478acf28b877ba97adf2a6891832d4fbcfbd7a95320f10ba0212964faff",
    "image": "b21d2a11f4ca48f5d3752b4f776a0fcada331c88caeba1f84779cc1ad5904792",
}
PROMPT_TOKENS = {"video": (512, 686), "image": (64, 176)}
PILOT_CONTROLS = {"majority": "D1", "elapsed": "D2", "actual-future-oracle": "D7"}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def require_fields(observed, expected, origin):
    for key, value in expected.items():
        if observed.get(key) != value:
            raise ValueError(f"{origin} mismatch for {key}: expected {value!r}, found {observed.get(key)!r}")


def verify_controls(inputs, manifest):
    def archive(key):
        entry = manifest["sources"][key]
        path = Path(entry["path"])
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Archived control digest mismatch: {key}")
        return np.load(path, allow_pickle=False)

    rows = manifest["rows"]
    expected_rows = [row["pilot_row"] for row in rows]
    expected_scenes = [row["scene"] for row in rows]
    expected_truth = [CLASSES.index(row["truth"]) for row in rows]
    controls = json.loads((inputs / "controls.json").read_text())
    expected = {}
    with archive("pilot_predictions") as pilot:
        for key, values in (
            ("row", expected_rows), ("scene", expected_scenes), ("target", expected_truth),
            ("end", [row["end"] for row in rows]),
        ):
            if not np.array_equal(pilot[key], values):
                raise ValueError(f"Archived pilot control membership mismatch: {key}")
        for name, key in PILOT_CONTROLS.items():
            expected[name] = pilot[f"{key}_prediction"].tolist()
    for method in ("current", "mlp"):
        for seed in (2026, 2027, 2028):
            name = f"{method}-seed{seed}"
            with archive(name) as baseline:
                for key, values in (("row", expected_rows), ("scene", expected_scenes), ("y", expected_truth)):
                    if not np.array_equal(baseline[key], values):
                        raise ValueError(f"Archived baseline control membership mismatch: {name} {key}")
                scores = baseline["standard"]
                if scores.shape != (len(rows), 3) or not np.isfinite(scores).all():
                    raise ValueError(f"Invalid archived control probabilities: {name}")
                expected[name] = scores.argmax(axis=1).tolist()
    if controls != expected:
        raise ValueError("Derived controls do not match pinned archived predictions")
    return controls


def verify_provenance(path, name, manifest_hash, source, runtime_hash, phase="validation"):
    size, mode = name.split("-", 1)
    if size not in REVISIONS or mode not in PROMPT_TOKENS or (mode == "image" and size != "4B"):
        raise ValueError(f"Unknown scored arm: {name}")
    provenance = json.loads((path / "provenance.json").read_text())
    require_fields(
        provenance,
        {
            "phase": phase, "checkpoint": f"Qwen/Qwen3.5-{size}", "revision": REVISIONS[size],
            "mode": mode, "manifest_sha256": manifest_hash, "source": source,
            "prompt_sha256": "a3a70ea7fe5cfcb334e67d7767168b97c268439f99650608e7976ea6d147bd2b",
            "dtype": "torch.bfloat16", "tp": 1, "batch_concurrency": 8, "timeout_s": 180,
            "seed": 2026, "temperature": 0, "max_tokens": 8, "retried_requests": 0,
        },
        f"{name} inference provenance",
    )
    visual_tokens, prompt_tokens = PROMPT_TOKENS[mode]
    require_fields(
        provenance["processor_proof"],
        {"visual_tokens": visual_tokens, "all_prompt_tokens": prompt_tokens,
         "prompt_sha256": RENDERED_PROMPTS[mode]},
        f"{name} processor provenance",
    )
    start = dict(line.split("=", 1) for line in (path.parent / "worker.start").read_text().splitlines())
    require_fields(
        start,
        {
            "phase": phase, "size": size, "mode": mode, "manifest_sha256": manifest_hash,
            "source": source, "runtime_sha256": runtime_hash, "uuid": provenance["gpu"],
        },
        f"{name} worker admission",
    )
    if Path(start["model_snapshot"]).name != REVISIONS[size]:
        raise ValueError(f"{name} worker snapshot mismatch")
    finish = dict(line.split("=", 1) for line in (path.parent / "worker.finish").read_text().splitlines())
    require_fields(finish, {"exit": "0"}, f"{name} worker completion")
    return mode


def ratios(counts):
    true = counts[..., :3, :].sum(axis=-1)
    predicted = counts[..., :, :3].sum(axis=-2)
    correct = np.diagonal(counts[..., :3, :3], axis1=-2, axis2=-1)
    precision = np.divide(correct, predicted, out=np.zeros_like(correct, dtype=float), where=predicted > 0)
    recall = np.divide(correct, true, out=np.zeros_like(correct, dtype=float), where=true > 0)
    f1 = np.divide(2 * correct, true + predicted, out=np.zeros_like(correct, dtype=float),
                   where=true + predicted > 0)
    return precision, recall, f1.mean(axis=-1)


def scene_confusion(prediction, truth, scene, n_scenes):
    matrix = np.zeros((n_scenes, 3, 4), dtype=np.int64)
    np.add.at(matrix, (scene, truth, prediction), 1)
    return matrix


def read_ledger(path, rows, mode):
    finish = json.loads((path / "finish.json").read_text())
    responses = [json.loads(line) for line in (path / "responses.jsonl").read_text().splitlines()]
    if len(responses) != len(rows):
        raise ValueError(f"Incomplete response ledger: {path}")
    statuses = {key: 0 for key in ("valid", "invalid", "timeout")}
    values = []
    for observed, row in zip(responses, rows, strict=True):
        if any(observed[key] != val for key, val in row.items()):
            raise ValueError(f"Response membership mismatch: {path}, {row['position']}")
        status = observed["status"]
        if status not in statuses:
            raise ValueError(f"Unknown response status: {path}, {row['position']}")
        statuses[status] += 1
        label = observed["prediction"]
        raw = observed["raw"]
        if status != "timeout":
            require_fields(
                observed, dict(zip(("visual_tokens", "prompt_tokens"), PROMPT_TOKENS[mode], strict=True)),
                f"{path} response {row['position']}",
            )
        if status == "valid" and label in CLASSES and raw == label:
            require_fields(
                observed, {"completion_token_ids": [LABEL_TOKENS[label], EOS_TOKEN], "finish_reason": "stop"},
                f"{path} response {row['position']}",
            )
            values.append(CLASSES.index(label))
        elif status == "invalid" and label is None and isinstance(raw, str) and raw not in CLASSES:
            values.append(3)
        elif status == "timeout" and raw is None and label is None:
            if any(observed.get(key) is not None for key in ("completion_token_ids", "finish_reason", "visual_tokens", "prompt_tokens")):
                raise ValueError(f"Timed-out response unexpectedly contains generation evidence: {path}, {row['position']}")
            values.append(3)
        else:
            raise ValueError(f"Inconsistent raw and parsed response: {path}, {row['position']}")
    if any(finish[key] != count for key, count in statuses.items()):
        raise ValueError(f"Inconsistent completion counts: {path}")
    valid = [row for row in responses if row["status"] == "valid"]
    elapsed = np.array([row["latency_seconds"] for row in responses])
    token_shapes = Counter(f"{row['visual_tokens']}/{row['prompt_tokens']}" for row in valid)
    meta = {
        **statuses,
        "prediction_counts": dict(Counter(row["prediction"] for row in valid)),
        "visual_and_total_prompt_token_counts": dict(token_shapes),
        "valid_responses_with_atypical_token_termination": 0,
        "p50_latency_s": float(np.median(elapsed)),
        "p95_latency_s": float(np.quantile(elapsed, 0.95)),
        "wall_seconds": finish["elapsed_seconds"],
        "windows_per_second": len(responses) / finish["elapsed_seconds"],
        "run_url": (path / "wandb-url").read_text().strip() if (path / "wandb-url").exists() else None,
    }
    return np.asarray(values), meta, responses


def summarize(inputs, arms, out, manifest_hash, source, runtime_hash):
    manifest_path = inputs / "validation.json"
    if digest(manifest_path) != manifest_hash:
        raise ValueError("Pinned validation manifest digest mismatch")
    manifest = json.loads(manifest_path.read_text())
    rows = manifest["rows"]
    controls = verify_controls(inputs, manifest)
    truth = np.array([CLASSES.index(row["truth"]) for row in rows])
    scenes, scene = np.unique([row["scene"] for row in rows], return_inverse=True)
    n_scenes = len(scenes)
    if len(rows) != 1429 or n_scenes != 30:
        raise ValueError("Unexpected validation size")
    rng = np.random.default_rng(2026)
    draws = rng.integers(n_scenes, size=(2000, n_scenes))
    weights = np.array([np.bincount(draw, minlength=n_scenes) for draw in draws])
    report, replicates, ledgers = {}, {}, {}
    predictions = {name: np.asarray(predictions) for name, predictions in controls.items()}
    arm_paths = [path.resolve() for path in arms.values()]
    if len(set(arm_paths)) != len(arm_paths):
        raise ValueError("A response ledger was used for multiple arms")
    for name, path in arms.items():
        if name in predictions:
            raise ValueError(f"Duplicate arm name: {name}")
        mode = verify_provenance(path, name, manifest_hash, source, runtime_hash)
        predictions[name], report[name], ledgers[name] = read_ledger(path, rows, mode)
    for name, arm in predictions.items():
        mat = scene_confusion(arm, truth, scene, n_scenes)
        confusion = mat.sum(axis=0)
        precision, recall, f1 = ratios(confusion)
        resampled = np.einsum("ds,spq->dpq", weights, mat)
        replicates[name] = ratios(resampled)[2]
        report.setdefault(name, {}).update(
            macro_f1=float(f1),
            precision=dict(zip(CLASSES, precision.tolist(), strict=True)),
            recall=dict(zip(CLASSES, recall.tolist(), strict=True)),
            confusion_with_invalid_column=confusion.tolist(),
        )
    for group in ("current", "mlp"):
        names = [f"{group}-seed{seed}" for seed in (2026, 2027, 2028)]
        seed_f1 = [report[name]["macro_f1"] for name in names]
        report[group] = {
            "macro_f1": float(np.mean(seed_f1)),
            "seed_sd_macro_f1": float(np.std(seed_f1, ddof=1)),
            "seed_macro_f1": dict(zip(names, seed_f1, strict=True)),
            "precision": {label: float(np.mean([report[name]["precision"][label] for name in names]))
                          for label in CLASSES},
            "recall": {label: float(np.mean([report[name]["recall"][label] for name in names]))
                       for label in CLASSES},
        }
        replicates[group] = np.mean([replicates[name] for name in names], axis=0)

    contrasts = {}
    comparisons = [("4B-video", "4B-image")] if {"4B-video", "4B-image"} <= arms.keys() else []
    comparisons.extend(
        (name, baseline) for name in arms
        for baseline in ("majority", "elapsed", "current", "mlp", "actual-future-oracle")
    )
    comparisons.extend(combinations([name for name in arms if name.endswith("-video")], 2))
    for variant, comparison in comparisons:
        delta = replicates[variant] - replicates[comparison]
        contrasts[f"{variant} minus {comparison}"] = {
            "delta_macro_f1": report[variant]["macro_f1"] - report[comparison]["macro_f1"],
            "scene_bootstrap_95_percent": np.quantile(delta, [0.025, 0.975]).tolist(),
        }
    out.mkdir()
    np.savez_compressed(out / "scene-draws.npz", scenes=scenes, draws=draws)
    if {"4B-video", "4B-image"} <= ledgers.keys():
        with (out / "4B-video-image.jsonl").open("x") as file:
            for row, video, image in zip(rows, ledgers["4B-video"], ledgers["4B-image"], strict=True):
                if video["latest_frame_sha256"] != image["latest_frame_sha256"]:
                    raise ValueError(f"4B endpoint RGB mismatch: {row['position']}")
                fields = ("prediction", "status", "raw", "prompt_tokens", "visual_tokens",
                          "latency_seconds", "latest_frame_sha256")
                paired = {
                    **row, "video": {key: video.get(key) for key in fields},
                    "image": {key: image.get(key) for key in fields},
                }
                file.write(json.dumps(paired, allow_nan=False) + "\n")
    with (out / "summary.json").open("x") as file:
        json.dump({"windows": len(rows), "scenes": n_scenes, "arms": report, "contrasts": contrasts,
                   "manifest_sha256": manifest_hash, "controls_sha256": digest(inputs / "controls.json"),
                   "inference_source": source, "runtime_sha256": runtime_hash},
                  file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("arms", nargs="*", metavar="NAME=PATH")
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--inference-source", required=True)
    parser.add_argument("--runtime-sha256", required=True)
    args = parser.parse_args()
    arms = {}
    for value in args.arms:
        name, path = value.split("=", 1)
        if name in arms:
            parser.error(f"Duplicate arm name: {name}")
        arms[name] = Path(path)
    summarize(args.inputs, arms, args.output, args.manifest_sha256, args.inference_source, args.runtime_sha256)
