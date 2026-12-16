"""Load the pinned bottle-stream cohort and normalize on a chosen fitting split."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .bottle_stream_fit import FEATURE_DIM, _matched_rows

LABELS_SHA256 = "ddc860d77396267e76f31ee5fb1efac71f8a89a78974e96b9b64722362d36844"
POOLED_INDEX_SHA256 = "7b95873b46fc4aa5c6acbe10a086537087fad8dd8f193c066d7b088229fae49f"
WINDOW_COUNTS = (33043, 1429)
SCENE_COUNTS = (700, 30)
INNER_FIT_SCENES = 600
SPLIT_SEED = 2026
GRID_POSITIONS = 16
BATCH_ROWS = 1024


def _verify(path, expected):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"unexpected SHA-256 for {path}")


def _load_features(pooled, representations, name):
    entry = representations[name]
    path = pooled / entry["path"]
    _verify(path, entry["sha256"])
    return np.load(path, mmap_mode="r")


def _copy_features(features, indices, device):
    result = torch.empty((len(indices), features.shape[1]), dtype=torch.float32, device=device)
    for start in range(0, len(indices), BATCH_ROWS):
        block = features[indices[start : start + BATCH_ROWS]]
        if not np.isfinite(block).all():
            raise ValueError("nonfinite matched stream features")
        result[start : start + len(block)].copy_(torch.from_numpy(block))
    return result


def load_data(pilot: Path, pooled: Path, device, spatial=True):
    """Return raw device tensors in matched train-then-validation row order."""
    labels_path = pilot / "labels.npz"
    index_path = pooled / "index.json"
    _verify(labels_path, LABELS_SHA256)
    _verify(index_path, POOLED_INDEX_SHA256)
    representations = json.loads(index_path.read_text())["representations"]
    features = _load_features(pooled, representations, "global")
    with np.load(labels_path) as labels:
        arrays = dict(labels)

    train_rows, validation_rows = _matched_rows(features, arrays)
    if (len(train_rows), len(validation_rows)) != WINDOW_COUNTS:
        raise ValueError("unexpected matched stream window counts")
    train_scenes = np.unique(arrays["scene"][train_rows])
    validation_scenes = np.unique(arrays["scene"][validation_rows])
    if (len(train_scenes), len(validation_scenes)) != SCENE_COUNTS:
        raise ValueError("unexpected matched stream scene counts")
    fit_scenes = np.random.default_rng(SPLIT_SEED).permutation(train_scenes)[:INNER_FIT_SCENES]

    rows = np.concatenate((train_rows, validation_rows))
    current, future = arrays["current"][rows], arrays["future"][rows]
    if not np.array_equal(future, current + 4):
        raise ValueError("unexpected matched stream horizon")
    train = arrays["train"][rows]
    scene = arrays["scene"][rows]
    grid = None
    if spatial:
        cells = _load_features(pooled, representations, "4x4")
        if cells.shape != (len(features), GRID_POSITIONS * FEATURE_DIM) or cells.dtype != np.float32:
            raise ValueError("unexpected float32 4x4 pooled feature shape")
        grid = _copy_features(cells, current, device).reshape(len(rows), GRID_POSITIONS, FEATURE_DIM)

    return {
        "x": _copy_features(features, current, device),
        "future": _copy_features(features, future, device),
        "grid": grid,
        "y": torch.as_tensor(arrays["target"][rows], dtype=torch.long, device=device),
        "scene": torch.as_tensor(scene, dtype=torch.long, device=device),
        "row": torch.as_tensor(rows, dtype=torch.long, device=device),
        "train": torch.as_tensor(train, dtype=torch.bool, device=device),
        "inner": torch.as_tensor(train & np.isin(scene, fit_scenes), dtype=torch.bool, device=device),
    }


def _fit_normalization(values, rows):
    total = values.new_zeros(values.shape[1:], dtype=torch.float64)
    squared = torch.zeros_like(total)
    for indices in rows.split(BATCH_ROWS):
        block = values.index_select(0, indices).double()
        total += block.sum(dim=0)
        squared += block.square_().sum(dim=0)
    mean = total / len(rows)
    scale = (squared / len(rows) - mean.square()).clamp_min_(0).sqrt_()
    return mean.float(), torch.where(scale < 1e-6, 1.0, scale).float()


def _apply_normalization(values, mean, scale):
    result = torch.empty_like(values)
    for block, destination in zip(values.split(BATCH_ROWS), result.split(BATCH_ROWS), strict=True):
        torch.sub(block, mean, out=destination)
        destination.div_(scale)
    return result


@torch.no_grad()
def standardize(data, mask):
    """Fit population statistics on masked current rows and reuse them for future rows."""
    if mask.dtype != torch.bool or mask.shape != data["train"].shape:
        raise ValueError("expected a boolean fitting mask over stream rows")
    if (mask & ~data["train"]).any():
        raise ValueError("fitting mask includes outer validation")
    rows = mask.nonzero(as_tuple=True)[0]
    if len(rows) == 0:
        raise ValueError("fitting mask is empty")
    mean, scale = _fit_normalization(data["x"], rows)
    result = dict(data)
    result.update(
        x=_apply_normalization(data["x"], mean, scale),
        future=_apply_normalization(data["future"], mean, scale),
        mean=mean,
        scale=scale,
        grid_mean=None,
        grid_scale=None,
    )
    if data["grid"] is not None:
        grid_mean, grid_scale = _fit_normalization(data["grid"], rows)
        result.update(
            grid=_apply_normalization(data["grid"], grid_mean, grid_scale),
            grid_mean=grid_mean,
            grid_scale=grid_scale,
        )
    return result
