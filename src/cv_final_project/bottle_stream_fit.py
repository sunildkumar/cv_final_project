"""Fit matched bottle stream classifiers from pooled CPU features."""

from collections.abc import Callable, Mapping
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .bottle_stream import Target, stream_classification_metrics
from .video.bottle_oracle_cache import FPS

SEED = 2026
BATCH_SIZE = 256
EPOCHS = 20
HIDDEN_DIM = 128
DROPOUT = 0.1
LEARNING_RATE = 0.0003
WEIGHT_DECAY = 0.01
FEATURE_DIM = 1024
CLASSES = len(Target)
ARMS = {
    "D1": "majority",
    "D2": "elapsed",
    "D4": "current",
    "D6": "persistence",
    "D7": "oracle",
}


def _matched_rows(features, arrays):
    if features.ndim != 2 or features.shape[1] != FEATURE_DIM or features.dtype != np.float32:
        raise ValueError(f"expected float32 pooled features with {FEATURE_DIM} columns")
    return _matched_label_rows(arrays, len(features))


def _matched_label_rows(arrays, feature_count=None):
    n = len(arrays["target"])
    for key in ("current", "future", "target", "train", "scene", "end", "episode"):
        values = arrays[key]
        kinds = "b" if key == "train" else "iu"
        if values.shape != (n,) or values.dtype.kind not in kinds:
            raise ValueError(f"invalid stream array: {key}")
    if not np.isin(arrays["target"], (-1, *Target)).all():
        raise ValueError("unknown target code")
    for key in ("current", "future"):
        if np.any(arrays[key] < -1) or (
            feature_count is not None and np.any(arrays[key] >= feature_count)
        ):
            raise ValueError(f"pooled feature index out of bounds: {key}")
    if any(np.any(arrays[key] < 0) for key in ("scene", "episode", "end")):
        raise ValueError("negative scene, episode or endpoint")
    matched = (arrays["target"] >= 0) & (arrays["current"] >= 0) & (arrays["future"] >= 0)
    train = np.flatnonzero(matched & arrays["train"])
    validation = np.flatnonzero(matched & ~arrays["train"])
    if not len(train) or not len(validation):
        raise ValueError("train and validation each require matched labeled windows")
    for key in ("scene", "episode"):
        if np.intersect1d(arrays[key][train], arrays[key][validation]).size:
            raise ValueError(f"train and validation overlap on {key}")
    return train, validation


def _batches(indices):
    for start in range(0, len(indices), BATCH_SIZE):
        yield indices[start : start + BATCH_SIZE]


def _normalization(values, indices):
    total = np.zeros(values.shape[1], dtype=np.float64)
    squared = np.zeros_like(total)
    for batch in _batches(indices):
        block = values[batch].astype(np.float64)
        total += block.sum(axis=0)
        squared += np.square(block).sum(axis=0)
    mean = total / len(indices)
    scale = np.sqrt(np.maximum(0, squared / len(indices) - np.square(mean)))
    return mean.astype(np.float32), np.where(scale < 1e-6, 1.0, scale).astype(np.float32)


def _standardize(values, indices, mean, scale):
    result = np.empty((len(indices), values.shape[1]), dtype=np.float32)
    for block in _batches(np.arange(len(indices))):
        result[block] = (values[indices[block]] - mean) / scale
        if not np.isfinite(result[block]).all():
            raise ValueError("nonfinite matched stream features")
    return torch.from_numpy(result)


def _forward(model, inputs, batch):
    first = inputs[0][batch]
    if len(inputs) == 1:
        return model(first)
    second = first if inputs[0] is inputs[1] else inputs[1][batch]
    return model(torch.cat((first, second), dim=1))


@torch.no_grad()
def _evaluate(model, inputs, targets, weights):
    model.eval()
    probabilities = []
    numerator = 0.0
    for batch in _batches(torch.arange(len(targets), device="cpu")):
        logits = _forward(model, inputs, batch)
        numerator += F.cross_entropy(logits, targets[batch], weight=weights, reduction="sum").item()
        probabilities.append(logits.softmax(dim=1).numpy())
    probabilities = np.concatenate(probabilities)
    scores = stream_classification_metrics(targets.numpy(), probabilities.argmax(axis=1))
    denominator = weights[targets].sum().item()
    scores["weighted_loss"] = numerator / denominator if denominator else None
    return scores, probabilities


def _fit_arm(arm, train, validation, targets, weights, normalization, output, epochs, log, *,
             input_name=None, seed: int = SEED):
    if input_name is None:
        input_name = ARMS[arm]
    dimension = sum(values.shape[1] for values in train)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(dimension, HIDDEN_DIM, device="cpu"), nn.GELU(), nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_DIM, CLASSES, device="cpu"),
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        best_score = -1.0
        train_weight = weights[targets[0]].sum().item()
        for epoch in range(1, EPOCHS + 1):
            model.train()
            numerator = 0.0
            for batch in _batches(torch.randperm(len(targets[0]), generator=generator, device="cpu")):
                logits = _forward(model, train, batch)
                labels = targets[0][batch]
                summed = F.cross_entropy(logits, labels, weight=weights, reduction="sum")
                loss = summed / weights[labels].sum()
                if not torch.isfinite(loss):
                    raise ValueError(f"nonfinite {arm} training loss at epoch {epoch}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                numerator += summed.item()
            train_loss = numerator / train_weight
            validation_scores, probabilities = _evaluate(model, validation, targets[1], weights)
            record = {
                "arm": arm, "epoch": epoch, "train_weighted_loss": train_loss,
                "validation": validation_scores,
            }
            epochs.write(json.dumps(record, allow_nan=False) + "\n")
            epochs.flush()
            log({
                f"{arm}/epoch": epoch,
                f"{arm}/train_weighted_loss": train_loss,
                **{f"{arm}/validation_{metric}": validation_scores[metric]
                   for metric in ("weighted_loss", "macro_f1", "balanced_accuracy")},
            })
            if validation_scores["macro_f1"] > best_score:
                best_score = validation_scores["macro_f1"]
                best_epoch = epoch
                best_state = deepcopy(model.state_dict())
                best_validation = validation_scores
                best_probabilities = probabilities

    model.load_state_dict(best_state)
    best_train, _ = _evaluate(model, train, targets[0], weights)
    checkpoint = f"{arm}.pt"
    with (output / checkpoint).open("xb") as handle:
        torch.save({
            "arm": arm, "input": input_name, "input_dim": dimension, "hidden_dim": HIDDEN_DIM,
            "dropout": DROPOUT, "class_order": best_validation["class_order"],
            "epoch": best_epoch, "model_state_dict": best_state,
            "mean": torch.from_numpy(normalization[0]), "scale": torch.from_numpy(normalization[1]),
        }, handle)
    return {
        "input": input_name, "best_epoch": best_epoch, "checkpoint": checkpoint,
        "train": best_train, "validation": best_validation,
    }, best_probabilities


def fit(
    features: np.ndarray,
    arrays: Mapping[str, np.ndarray],
    output: Path,
    log: Callable[[dict], None],
) -> dict:
    """Fit all arms using one labeled current/future intersection and a scene-disjoint split.

    The train current moments standardize both timestamps. The D2 input uses the elapsed
    frame endpoint in seconds, standardized with its own train-only moments.
    """
    output = Path(output)
    train, validation = _matched_rows(features, arrays)
    rows = np.concatenate((train, validation))
    n_train = len(train)
    labels = arrays["target"][rows].astype(np.int64)
    targets = torch.from_numpy(labels[:n_train]), torch.from_numpy(labels[n_train:])
    counts = np.bincount(labels[:n_train], minlength=CLASSES)
    if (counts == 0).any():
        raise ValueError("matched training windows must contain all three classes")
    weights = torch.from_numpy((n_train / (CLASSES * counts)).astype(np.float32))

    features_norm = _normalization(features, arrays["current"][train])
    current = _standardize(features, arrays["current"][rows], *features_norm)
    future = _standardize(features, arrays["future"][rows], *features_norm)
    seconds = arrays["end"].astype(np.float32).reshape(-1, 1) / FPS
    elapsed_norm = _normalization(seconds, train)
    elapsed = _standardize(seconds, rows, *elapsed_norm)

    predictions = {"row": validation}
    predictions.update({key: arrays[key][validation] for key in ("scene", "episode", "end", "target")})
    arm_results = {}
    majority = int(counts.argmax())
    priors = (counts / n_train).astype(np.float32)
    arm_results["D1"] = {
        "input": ARMS["D1"], "best_epoch": None, "majority_class": majority,
        "train": stream_classification_metrics(labels[:n_train], np.full(n_train, majority)),
        "validation": stream_classification_metrics(labels[n_train:], np.full(len(validation), majority)),
    }
    predictions["D1_prediction"] = np.full(len(validation), majority)
    predictions["D1_probability"] = np.tile(priors, (len(validation), 1))

    with (output / "fit-epochs.jsonl").open("x") as epochs:
        for arm, inputs, normalization in (
            ("D2", (elapsed,), elapsed_norm), ("D4", (current,), features_norm),
            ("D6", (current, current), features_norm), ("D7", (current, future), features_norm),
        ):
            arm_results[arm], probabilities = _fit_arm(
                arm, tuple(values[:n_train] for values in inputs),
                tuple(values[n_train:] for values in inputs), targets, weights, normalization,
                output, epochs, log,
            )
            predictions[f"{arm}_prediction"] = probabilities.argmax(axis=1)
            predictions[f"{arm}_probability"] = probabilities

    with (output / "fit-validation-predictions.npz").open("xb") as handle:
        np.savez_compressed(handle, **predictions)
    return {
        "arms": arm_results,
        "membership": {
            split: {
                "rows": len(selected),
                "scenes": int(np.unique(arrays["scene"][selected]).size),
                "episodes": int(np.unique(arrays["episode"][selected]).size),
            }
            for split, selected in (("train", train), ("validation", validation))
        },
        "configuration": {
            "device": "cpu", "seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
            "hidden_dim": HIDDEN_DIM, "dropout": DROPOUT, "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
            "class_weights": weights.tolist(),
            "input_normalization": "train current embedding; train elapsed time for D2",
            "elapsed_fps": FPS, "selection": "highest validation macro-F1, earliest tie",
        },
        "epochs_file": "fit-epochs.jsonl",
        "validation_predictions_file": "fit-validation-predictions.npz",
    }
