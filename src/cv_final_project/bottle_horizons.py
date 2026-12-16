"""Fit locked bottle-stream pipelines at one horizon on the development cache."""

import json
from pathlib import Path

import numpy as np
import torch

from .bottle_stream import Target
from .bottle_stream_fit import _matched_rows
from .bottle_stream_labels import _episode_map, _first_terminal, build_labels
from .stream_tune import Study, candidates, predict, subset
from .stream_tune_data import (
    POOLED_INDEX_SHA256, SCENE_COUNTS, WINDOW_COUNTS, _copy_features,
    _load_features, _verify, standardize,
)
from .stream_tune_loop import class_weights, score
from .video.bottle_oracle_cache import FPS, FRAMES

EVENTS_SHA256 = "b1aa132168bea65c94ff803a619035cf4adb5e6d226eb1454abc28d3ae0ab85b"
HORIZONS = (10, 20, 40, 60, 80)
SEEDS = (2026, 2027, 2028)


def profiles(seed):
    """Return the full-training refit settings from the two-second audit."""
    choices = {
        "current": ("current", 4, 19),
        "oracle": ("pair", 0, 20),
        "predictor": ("mlp", 8, 15),
        "forecast": ("pair", 5, 19),
    }
    return {
        name: {"kind": kind, "epoch": epoch, "trial": trial,
               "cfg": dict(candidates(kind)[trial], seed=seed)}
        for name, (kind, trial, epoch) in choices.items()
    }


def annotate_rows(arrays, events, pooled, rows):
    """Associate each evaluation row with its first terminal event."""
    annotations = _episode_map(events)
    terminals = [
        _first_terminal(annotations[episode["episode_id"]])[0]
        for episode in pooled["episodes"]
    ]
    terminal_rows = [terminals[index] for index in arrays["episode"][rows]]
    metadata = {key: arrays[key][rows] for key in ("current", "future", "end", "episode", "scene", "target")}
    metadata["current_row"] = metadata.pop("current")
    metadata["row"] = rows
    metadata["first_terminal"] = np.asarray([
        terminal.subtype if terminal else "censored" for terminal in terminal_rows
    ])
    metadata["terminal_frame"] = np.asarray([
        terminal.frame if terminal else -1 for terminal in terminal_rows
    ], dtype=np.int64)
    if any(
        label == Target.FAIL and (terminal is None or terminal.target != Target.FAIL)
        for label, terminal in zip(metadata["target"], terminal_rows, strict=True)
    ):
        raise ValueError("positive failure row has no matching first terminal failure")
    return metadata


def load_horizon(pooled: Path, events_path: Path, horizon, device):
    _verify(events_path, EVENTS_SHA256)
    index_path = pooled / "index.json"
    _verify(index_path, POOLED_INDEX_SHA256)
    index = json.loads(index_path.read_text())
    events = json.loads(events_path.read_text())
    arrays, coverage = build_labels(events, index, horizon_frames=horizon)
    if tuple(coverage["scene_counts"].values()) != SCENE_COUNTS:
        raise ValueError("unexpected development scene counts")
    features = _load_features(pooled, index["representations"], "global")
    train_rows, val_rows = _matched_rows(features, arrays)
    if horizon == 40 and (len(train_rows), len(val_rows)) != WINDOW_COUNTS:
        raise ValueError("unexpected two-second window counts")
    if horizon == 40:
        for rows, counts in ((train_rows, [19985, 8766, 4292]), (val_rows, [849, 352, 228])):
            np.testing.assert_array_equal(np.bincount(arrays["target"][rows]), counts)
    rows = np.concatenate((train_rows, val_rows))
    current, future = arrays["current"][rows], arrays["future"][rows]
    stride = coverage["stride_frames"]
    if horizon % stride or not np.array_equal(future, current + horizon // stride):
        raise ValueError("unexpected matched feature offset")
    coverage["matched_scenes"] = {
        split: np.unique(arrays["scene"][selected]).tolist()
        for split, selected in (("train", train_rows), ("validation", val_rows))
    }
    coverage["split_scenes"] = {
        split: sorted({episode["scene_id"] for episode in events["episodes"] if episode["split"] == split})
        for split in ("train", "validation")
    }
    meta = annotate_rows(arrays, events, index, val_rows)
    data = {
        "x": _copy_features(features, current, device),
        "future": _copy_features(features, future, device),
        "grid": None,
        "y": torch.as_tensor(arrays["target"][rows], dtype=torch.long, device=device),
        "train": torch.as_tensor(arrays["train"][rows], dtype=torch.bool, device=device),
    }
    return data, meta, coverage, index["representations"]["global"]["sha256"]


def fit_horizon(raw, config, metadata, out, log):
    """Use fixed epochs; validation scores never influence a checkpoint."""
    data = standardize(raw, raw["train"])
    torch.save({key: data[key].cpu() for key in ("mean", "scale")}, out / "norm.pt")
    train = data["train"]
    validation = ~train
    weights = class_weights(data["y"][train])
    study = Study("mlp", data, out, log)

    def fit_component(name, second, *, predictor=False, oracle=None):
        profile = config["profiles"][name]
        return study.train(
            name, profile["kind"], subset(data, train, second, predictor),
            subset(data, validation, second, predictor), profile["cfg"],
            oracle=oracle, fixed_epochs=profile["epoch"],
        )

    probabilities = dict(metadata)
    results = {}
    for name, second in (("current", None), ("oracle", data["future"])):
        model, details = fit_component(name, second)
        metrics, values = score(model, subset(data, validation, second), weights)
        results[name] = {"fit": details, "validation": metrics}
        probabilities[name] = values.cpu().numpy()
    oracle = model
    predictor, results["predictor"] = fit_component("predictor", None, predictor=True, oracle=oracle)
    predicted = predict(predictor, data, torch.ones_like(train))
    results["copy_mse"] = (data["x"][validation] - data["future"][validation]).square().mean().item()
    classifier, details = fit_component("forecast", predicted)
    metrics, values = score(classifier, subset(data, validation, predicted), weights)
    results["forecast"] = {"fit": details, "validation": metrics}
    probabilities["forecast"] = values.cpu().numpy()
    np.savez_compressed(out / "validation.npz", **probabilities)
    return results


def verify_reference(metadata_file, current_build, mlp_build, seed):
    """Compare H=40 results to the matched outer validation refit archives."""
    output = {}
    with (
        np.load(metadata_file) as data,
        np.load(current_build / f"s{seed}.npz") as current,
        np.load(mlp_build / f"s{seed}.npz") as mlp,
    ):
        for reference in (current, mlp):
            for actual, archived in (("row", "row"), ("scene", "scene"), ("target", "y")):
                np.testing.assert_array_equal(data[actual], reference[archived])
        for arm, reference in (("current", current), ("forecast", mlp)):
            new, old = data[arm], reference["standard"]
            if new.shape != old.shape:
                raise ValueError(f"archived probability shape differs for {arm}")
            output[arm] = {
                "max_absolute_probability_difference": float(np.abs(new - old).max()),
                "matching_argmax": int((new.argmax(1) == old.argmax(1)).sum()),
                "windows": len(new),
            }
    oracle_metadata = json.loads((mlp_build / f"s{seed}.json").read_text())["oracle"]
    output["oracle_archived_metrics"] = oracle_metadata
    return output


def static_config(horizon, seed):
    return {
        "horizon_frames": horizon,
        "horizon_seconds": horizon / FPS,
        "overlapping_frames": max(0, FRAMES - horizon),
        "seed": seed,
        "events_sha256": EVENTS_SHA256,
        "pooled_index_sha256": POOLED_INDEX_SHA256,
        "profiles": profiles(seed),
        "optimizer": "AdamW",
        "dtype": "FP32",
        "normalization": "training current embedding",
        "selection": "fixed final epoch from two-second refit",
        "class_order": [target.name.lower() for target in Target],
    }
