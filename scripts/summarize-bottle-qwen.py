#!/usr/bin/env python3
"""Score finished Qwen ledgers with the archived matched control predictions."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np


CLASSES = ("continue", "fail", "complete")
LABEL_TOKENS = {"continue": 9252, "fail": 17854, "complete": 14311}
EOS_TOKEN = 248046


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


def read_ledger(path, rows):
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
        statuses[status] += 1
        label = observed["prediction"]
        if status == "valid" and label in CLASSES and observed["raw"] == label:
            values.append(CLASSES.index(label))
        elif status in ("invalid", "timeout") and label is None:
            values.append(3)
        else:
            raise ValueError(f"Inconsistent raw and parsed response: {path}, {row['position']}")
    if any(finish[key] != count for key, count in statuses.items()):
        raise ValueError(f"Inconsistent completion counts: {path}")
    valid = [row for row in responses if row["status"] == "valid"]
    elapsed = np.array([row["latency_seconds"] for row in responses])
    token_shapes = Counter(f"{row['visual_tokens']}/{row['prompt_tokens']}" for row in valid)
    atypical = sum(
        row["completion_token_ids"] != [LABEL_TOKENS[row["prediction"]], EOS_TOKEN]
        or row["finish_reason"] != "stop"
        for row in valid
    )
    meta = {
        **statuses,
        "prediction_counts": dict(Counter(row["prediction"] for row in valid)),
        "visual_and_total_prompt_token_counts": dict(token_shapes),
        "valid_responses_with_atypical_token_termination": atypical,
        "p50_latency_s": float(np.median(elapsed)),
        "p95_latency_s": float(np.quantile(elapsed, 0.95)),
        "wall_seconds": finish["elapsed_seconds"],
        "windows_per_second": len(responses) / finish["elapsed_seconds"],
        "run_url": (path / "wandb-url").read_text().strip() if (path / "wandb-url").exists() else None,
    }
    return np.asarray(values), meta, responses


def summarize(inputs, arms, out):
    manifest = json.loads((inputs / "validation.json").read_text())
    rows = manifest["rows"]
    controls = json.loads((inputs / "controls.json").read_text())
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
    for name, path in arms.items():
        if name in predictions:
            raise ValueError(f"Duplicate arm name: {name}")
        predictions[name], report[name], ledgers[name] = read_ledger(path, rows)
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
        json.dump({"windows": len(rows), "scenes": n_scenes, "arms": report, "contrasts": contrasts},
                  file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("arms", nargs="*", metavar="NAME=PATH")
    args = parser.parse_args()
    arms = {}
    for value in args.arms:
        name, path = value.split("=", 1)
        if name in arms:
            parser.error(f"Duplicate arm name: {name}")
        arms[name] = Path(path)
    summarize(args.inputs, arms, args.output)
