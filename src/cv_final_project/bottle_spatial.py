"""Two-second bottle stream forecasting with a full 4x4 grid target."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import subprocess

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .bottle_stream import Target
from .bottle_stream_fit import _matched_label_rows
from .bottle_stream_predictors import FEATURE_DIM, GRID_SIZE
from .stream_tune import SEEDS, save_json
from .stream_tune_data import (
    LABELS_SHA256, POOLED_INDEX_SHA256, SCENE_COUNTS, WINDOW_COUNTS, _copy_features,
    _fit_normalization, _load_features, _verify,
)
from .stream_tune_loop import class_weights, fit, score
from .video.bottle_oracle_cache import FUTURE_OFFSET

BATCH = 256
LEARNING_RATE = 0.0003
WEIGHT_DECAY = 0.1
PREDICTOR_EPOCHS = 15
HEAD_EPOCHS = 8
PREDICTOR_WIDTH = 128
HEAD_WIDTH = 64
DROPOUT = 0.35
MEMORY_LIMIT = 20 * 2**30


class SpatialForecast(nn.Module):
    """Forecast one residual for each aligned spatial token."""

    def __init__(self, feature_dim=FEATURE_DIM):
        super().__init__()
        self.projection = nn.Linear(feature_dim, PREDICTOR_WIDTH)
        self.positions = nn.Parameter(torch.randn(1, GRID_SIZE, PREDICTOR_WIDTH) * 0.02)
        self.blocks = nn.Sequential(*(nn.TransformerEncoderLayer(
            PREDICTOR_WIDTH, nhead=4, dim_feedforward=4 * PREDICTOR_WIDTH, dropout=DROPOUT,
            activation="gelu", batch_first=True, norm_first=True,
        ) for _ in range(2)))
        self.norm = nn.LayerNorm(PREDICTOR_WIDTH)
        self.readout = nn.Linear(PREDICTOR_WIDTH, feature_dim)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def predict(self, current, grid=None):
        context = self.blocks(self.projection(current) + self.positions)
        return current + self.readout(self.norm(context))

    def loss(self, current, future, grid=None, oracle=None, beta=0.0):
        return F.mse_loss(self.predict(current), future)


class SpatialClassifier(nn.Module):
    """Mix paired per-cell features and then mix the cells in fixed grid order."""

    def __init__(self, feature_dim=FEATURE_DIM):
        super().__init__()
        self.projection = nn.Linear(2 * feature_dim, HEAD_WIDTH)
        self.positions = nn.Parameter(torch.randn(1, GRID_SIZE, HEAD_WIDTH) * 0.02)
        self.mix = nn.Sequential(
            nn.Linear(GRID_SIZE * HEAD_WIDTH, HEAD_WIDTH),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HEAD_WIDTH, len(Target)),
        )

    def forward(self, current, second):
        cells = torch.cat((current, second), dim=-1)
        encoded = F.gelu(self.projection(cells) + self.positions)
        return self.mix(encoded.flatten(start_dim=1))


def load_grids(pilot, pooled, device):
    labels_path = pilot / "labels.npz"
    index_path = pooled / "index.json"
    _verify(labels_path, LABELS_SHA256)
    _verify(index_path, POOLED_INDEX_SHA256)
    index = json.loads(index_path.read_text())
    features = _load_features(pooled, index["representations"], "4x4")
    if features.ndim != 2 or features.shape[1] != GRID_SIZE * FEATURE_DIM or features.dtype != np.float32:
        raise ValueError("expected v1 float32 4x4 grid with 1024 channels")
    with np.load(labels_path, allow_pickle=False) as archive:
        labels = dict(archive)
    train, val = _matched_label_rows(labels, len(features))
    if (len(train), len(val)) != WINDOW_COUNTS or (
            len(np.unique(labels["scene"][train])), len(np.unique(labels["scene"][val]))) != SCENE_COUNTS:
        raise ValueError("unexpected matched spatial cohort")
    rows = np.concatenate((train, val))
    current_rows, future_rows = labels["current"][rows], labels["future"][rows]
    if not np.array_equal(future_rows, current_rows + 4):
        raise ValueError("unexpected spatial cache horizon")
    current = _copy_features(features, current_rows, device).reshape(-1, GRID_SIZE, FEATURE_DIM)
    future = _copy_features(features, future_rows, device).reshape_as(current)
    y = torch.as_tensor(labels["target"][rows], dtype=torch.long, device=device)
    arrays = dict(row=val, scene=labels["scene"][val], y=labels["target"][val])
    return current, future, y, len(train), arrays


@torch.no_grad()
def normalize_grids(current, future, train_count):
    """Normalize both grids in place using training current cell statistics."""
    indices = torch.arange(train_count, device=current.device)
    mean, scale = _fit_normalization(current, indices)
    for grid in (current, future):
        grid.sub_(mean).div_(scale)
    return mean, scale


@torch.no_grad()
def forecast(model, current):
    model.eval()
    predicted = torch.empty_like(current)
    for source, destination in zip(current.split(BATCH), predicted.split(BATCH), strict=True):
        destination.copy_(model.predict(source))
        if not destination.isfinite().all():
            raise ValueError("nonfinite spatial forecast")
    return predicted


@torch.no_grad()
def copy_mse(current, future):
    sum_squared = current.new_zeros((), dtype=torch.float64)
    for x, y in zip(current.split(BATCH), future.split(BATCH), strict=True):
        sum_squared += (x - y).square().sum(dtype=torch.float64)
    return (sum_squared / current.numel()).item()


def initialized(model_type, seed, device):
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        return model_type().to(device)


def fit_component(model, train, val, cfg, epochs, log, *, predictor=False):
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    _, history = fit(model, train, val, cfg, predictor=predictor, epochs=epochs, fixed=True, log=log)
    updates = [name for name, parameter in model.named_parameters()
               if not torch.equal(parameter, before[name])]
    if not updates or not all(parameter.isfinite().all() for parameter in model.parameters()):
        raise ValueError("spatial fit produced no update or nonfinite weights")
    model.eval().requires_grad_(False)
    return dict(final=history[-1], history=history, updated_tensors=updates,
                parameters=sum(p.numel() for p in model.parameters()))


def run_seed(current, future, y, train_count, arrays, out, seed, qualify, log):
    device = current.device
    fitting = slice(0, train_count)
    validation = slice(train_count, None)
    cfg = dict(batch=BATCH, lr=LEARNING_RATE, wd=WEIGHT_DECAY, seed=seed)

    def record(component):
        def write(row):
            log({f"seed{seed}/{component}/{key}": value for key, value in row.items()})
            print(seed, component, row, flush=True)
        return write

    def prediction_tuple(rows):
        return current[rows], None, future[rows]

    predictor = initialized(SpatialForecast, seed, device)
    with torch.no_grad():
        if not torch.equal(predictor.predict(current[:4]), current[:4]):
            raise ValueError("initialized cell predictor must copy current grid")
    outputs = {"seed": seed, "copy_validation_mse": copy_mse(current[validation], future[validation])}
    outputs["predictor"] = fit_component(
        predictor, prediction_tuple(fitting), prediction_tuple(validation), cfg,
        1 if qualify else PREDICTOR_EPOCHS, record("predictor"), predictor=True,
    )
    prediction = forecast(predictor, current)
    if torch.equal(prediction[validation], current[validation]):
        raise ValueError("fitted spatial forecaster still copies current grid")
    weights = class_weights(y[fitting])
    probabilities = dict(arrays)
    outputs["arms"] = {}
    checkpoint = {"predictor": predictor.state_dict()}
    for arm, second in (("current", current), ("predicted", prediction), ("true", future)):
        head = initialized(SpatialClassifier, seed, device)
        train = current[fitting], second[fitting], y[fitting]
        val = current[validation], second[validation], y[validation]
        details = fit_component(head, train, val, cfg, 1 if qualify else HEAD_EPOCHS, record(arm))
        metrics, probs = score(head, val, weights)
        if not probs.isfinite().all() or not torch.allclose(probs.sum(dim=1), torch.ones_like(probs[:, 0])):
            raise ValueError(f"invalid spatial validation probabilities for {arm}")
        probabilities[arm] = probs.cpu().numpy()
        outputs["arms"][arm] = dict(details, validation=metrics)
        checkpoint[arm] = head.state_dict()
    np.savez_compressed(out / f"s{seed}.npz", **probabilities)
    torch.save(checkpoint, out / f"s{seed}.pt")
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "pooled", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("mode", choices=("qualify", "build"))
    args = parser.parse_args()

    if torch.cuda.device_count() != 1:
        raise RuntimeError("spatial diagnostic requires one admitted GPU")
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    qualify = args.mode == "qualify"
    seeds = SEEDS[:1] if qualify else SEEDS
    config = dict(
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        mode=args.mode, seeds=seeds, torch=str(torch.__version__), cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(device), precision="FP32", horizon_frames=FUTURE_OFFSET,
        labels_sha256=LABELS_SHA256, pooled_index_sha256=POOLED_INDEX_SHA256, windows=WINDOW_COUNTS,
        scenes=SCENE_COUNTS, spatial_cells=GRID_SIZE, feature_dim=FEATURE_DIM,
        predictor_width=PREDICTOR_WIDTH, predictor_layers=2, head_width=HEAD_WIDTH,
        predictor_epochs=1 if qualify else PREDICTOR_EPOCHS, head_epochs=1 if qualify else HEAD_EPOCHS,
        lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, dropout=DROPOUT, batch=BATCH,
        selection="fixed final epoch", optimizer="AdamW",
    )
    save_json(args.out / "config.json", config)
    current, future, y, train_count, arrays = load_grids(args.pilot, args.pooled, device)
    mean, scale = normalize_grids(current, future, train_count)
    torch.save(dict(mean=mean.cpu(), scale=scale.cpu()), args.out / "norm.pt")

    def run_seeds(log):
        runs = []
        for seed in seeds:
            results = run_seed(current, future, y, train_count, arrays, args.out, seed, qualify, log)
            runs.append(results)
        allocated = torch.cuda.max_memory_allocated(device)
        reserved = torch.cuda.max_memory_reserved(device)
        if max(allocated, reserved) >= MEMORY_LIMIT:
            raise RuntimeError(f"spatial run exceeded device memory gate: {allocated} allocated, {reserved} reserved")
        return dict(config=config, seeds=runs, peak_allocated_bytes=allocated, peak_reserved_bytes=reserved)

    if qualify:
        save_json(args.out / "proof.json", run_seeds(lambda _: None))
    else:
        import wandb

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        name = f"fit-transformer-bottle-spatial-h2-seed2026-{timestamp}"
        with wandb.init(entity="cv-final-project", project="libero-forecasting", name=name,
                        config=config, dir=str(args.out.resolve()), mode="online") as tracker:
            print(tracker.url, flush=True)
            results = run_seeds(tracker.log)
            save_json(args.out / "results.json", dict(results, wandb_url=tracker.url))
    print("SUCCESS", flush=True)


if __name__ == "__main__":
    main()
