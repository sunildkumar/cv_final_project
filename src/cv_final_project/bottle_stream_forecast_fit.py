"""Fit a CPU bottle stream predictor and select it by validation feature MSE."""

from collections import defaultdict
from collections.abc import Callable
from copy import deepcopy
import json
from pathlib import Path

import torch
from torch.nn import functional as F

SEED = 2026
BATCH_SIZE = 256
EPOCHS = 20
LEARNING_RATE = 0.0003
WEIGHT_DECAY = 0.01


def _grid_batch(grid, rows):
    return None if grid is None else grid[rows].float()


def _train_epoch(model, x, future, grid, n_train, oracle, optimizer, generator):
    model.train()
    totals = defaultdict(float)
    order = torch.randperm(n_train, generator=generator, device="cpu")
    for rows in order.split(BATCH_SIZE):
        optimizer.zero_grad(set_to_none=True)
        loss, diagnostics = model.loss(x[rows], future[rows], grid=_grid_batch(grid, rows), oracle=oracle)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite forecast training loss")
        loss.backward()
        optimizer.step()
        totals["train_loss"] += loss.item() * len(rows)
        for key, value in diagnostics.items():
            totals[f"train_{key}"] += value.item() * len(rows)
    return {key: value / n_train for key, value in totals.items()}


@torch.no_grad()
def _evaluate(model, x, future, grid, start, stop, predictions=None):
    model.eval()
    squared_error = 0.0
    copy_squared_error = 0.0
    cosine_sum = 0.0
    for offset in range(start, stop, BATCH_SIZE):
        rows = slice(offset, min(offset + BATCH_SIZE, stop))
        current, target = x[rows], future[rows]
        predicted = model.predict(current, grid=_grid_batch(grid, rows))
        if predicted.shape != target.shape or not torch.isfinite(predicted).all():
            raise ValueError("forecast predictions must be finite and match future shape")
        squared_error += F.mse_loss(predicted, target, reduction="sum").item()
        copy_squared_error += F.mse_loss(current, target, reduction="sum").item()
        cosine_sum += F.cosine_similarity(predicted, target, dim=1).sum().item()
        if predictions is not None:
            predictions[rows] = predicted
    count = stop - start
    return {
        "mse": squared_error / (count * future.shape[1]),
        "copy_mse": copy_squared_error / (count * future.shape[1]),
        "cosine": cosine_sum / count,
    }


def fit_predictor(
    model: torch.nn.Module,
    x: torch.Tensor,
    future: torch.Tensor,
    grid: torch.Tensor | None,
    n_train: int,
    oracle,
    output: Path,
    log: Callable[[dict], None],
    *,
    seed: int = SEED,
) -> tuple[torch.Tensor, dict]:
    """Return selected-model predictions in row order and write epoch and checkpoint artifacts.

    The seed controls shuffling and training randomness. The caller initializes the model.
    """
    if x.ndim != 2 or x.shape != future.shape or not 0 < n_train < len(x):
        raise ValueError("matched current and future features require nonempty train and validation splits")
    if grid is not None and len(grid) != len(x):
        raise ValueError("current grid must contain one entry per matched row")

    output = Path(output)
    epochs_file = "epochs.jsonl"
    checkpoint = "checkpoint.pt"
    generator = torch.Generator(device="cpu").manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best_mse = float("inf")
    with torch.random.fork_rng(devices=[]), (output / epochs_file).open("x") as epochs:
        torch.random.default_generator.manual_seed(seed)
        for epoch in range(1, EPOCHS + 1):
            training = _train_epoch(model, x, future, grid, n_train, oracle, optimizer, generator)
            validation = _evaluate(model, x, future, grid, n_train, len(x))
            record = {
                "epoch": epoch,
                **training,
                **{f"validation_{key}": value for key, value in validation.items()},
            }
            epochs.write(json.dumps(record, allow_nan=False) + "\n")
            epochs.flush()
            log(record)
            if validation["mse"] < best_mse:
                best_mse = validation["mse"]
                best_epoch = epoch
                best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    predictions = torch.empty_like(future)
    train = _evaluate(model, x, future, grid, 0, n_train, predictions)
    validation = _evaluate(model, x, future, grid, n_train, len(x), predictions)
    with (output / checkpoint).open("xb") as handle:
        torch.save({"epoch": best_epoch, "model_state_dict": best_state}, handle)
    return predictions, {
        "best_epoch": best_epoch,
        "validation_mse": validation["mse"],
        "copy_mse": validation["copy_mse"],
        "train_mse": train["mse"],
        "validation_cosine": validation["cosine"],
        "train_cosine": train["cosine"],
        "checkpoint": checkpoint,
        "epochs_file": epochs_file,
    }
