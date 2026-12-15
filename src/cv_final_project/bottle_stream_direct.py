"""Fit the matched current-only spatial classifier with supervised labels."""

from collections.abc import Callable
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import bottle_stream_fit as pilot
from .bottle_stream import stream_classification_metrics
from .bottle_stream_predictors import GRID_SIZE, SpatialTransformer


class _DirectClassifier(nn.Module):
    """Use the spatial transform and paired-feature head in one classifier."""

    def __init__(self, seed: int):
        super().__init__()
        with torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            self.transformer = SpatialTransformer()
            torch.random.default_generator.manual_seed(seed)
            self.head = nn.Sequential(
                nn.Linear(2 * pilot.FEATURE_DIM, pilot.HIDDEN_DIM),
                nn.GELU(),
                nn.Dropout(pilot.DROPOUT),
                nn.Linear(pilot.HIDDEN_DIM, pilot.CLASSES),
            )

    def forward(self, current, grid):
        spatial = self.transformer.predict(current, grid.float())
        return self.head(torch.cat((current, spatial), dim=1))


@torch.no_grad()
def _evaluate(model, x, grid, targets, weights):
    model.eval()
    probabilities = []
    numerator = 0.0
    for batch in pilot._batches(torch.arange(len(targets), device="cpu")):
        logits = model(x[batch], grid[batch])
        numerator += F.cross_entropy(logits, targets[batch], weight=weights, reduction="sum").item()
        probabilities.append(logits.softmax(dim=1).numpy())
    probabilities = np.concatenate(probabilities)
    scores = stream_classification_metrics(targets.numpy(), probabilities.argmax(axis=1))
    scores["weighted_loss"] = numerator / weights[targets].sum().item()
    return scores, probabilities


def fit_direct(
    x: torch.Tensor,
    grid: torch.Tensor,
    targets: torch.Tensor,
    n_train: int,
    seed: int,
    output: Path,
    log: Callable[[dict], None],
) -> tuple[dict, np.ndarray]:
    """Fit on standardized current inputs ordered as training then validation."""
    if (
        x.ndim != 2 or x.shape[1] != pilot.FEATURE_DIM or x.dtype != torch.float32
        or x.device.type != "cpu" or not 0 < n_train < len(x)
    ):
        raise ValueError("expected standardized CPU float32 current features and nonempty splits")
    if (
        grid.shape != (len(x), GRID_SIZE, pilot.FEATURE_DIM)
        or not grid.is_floating_point() or grid.device.type != "cpu"
    ):
        raise ValueError("expected a standardized CPU floating-point grid for each row")
    if (
        targets.shape != (len(x),) or targets.dtype != torch.long or targets.device.type != "cpu"
        or ((targets < 0) | (targets >= pilot.CLASSES)).any()
    ):
        raise ValueError("expected a valid CPU long class label for each row")
    counts = np.bincount(targets[:n_train].numpy(), minlength=pilot.CLASSES)
    if (counts == 0).any():
        raise ValueError("matched training windows must contain all three classes")
    weights = torch.from_numpy((n_train / (pilot.CLASSES * counts)).astype(np.float32))

    x, grid = x.detach(), grid.detach()
    train_targets, validation_targets = targets[:n_train], targets[n_train:]
    train_weight = weights[train_targets].sum().item()
    output = Path(output)
    epochs_file = "direct-epochs.jsonl"
    checkpoint = "direct.pt"
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best_score = -1.0
    with torch.random.fork_rng(devices=[]), (output / epochs_file).open("x") as epochs:
        model = _DirectClassifier(seed)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=pilot.LEARNING_RATE, weight_decay=pilot.WEIGHT_DECAY,
        )
        for epoch in range(1, pilot.EPOCHS + 1):
            model.train()
            numerator = 0.0
            order = torch.randperm(n_train, generator=generator, device="cpu")
            for batch in pilot._batches(order):
                logits = model(x[batch], grid[batch])
                labels = train_targets[batch]
                summed = F.cross_entropy(logits, labels, weight=weights, reduction="sum")
                loss = summed / weights[labels].sum()
                if not torch.isfinite(loss):
                    raise ValueError(f"nonfinite direct training loss at epoch {epoch}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                numerator += summed.item()
            train_loss = numerator / train_weight
            validation_scores, probabilities = _evaluate(
                model, x[n_train:], grid[n_train:], validation_targets, weights,
            )
            record = {
                "arm": "direct", "epoch": epoch, "train_weighted_loss": train_loss,
                "validation": validation_scores,
            }
            epochs.write(json.dumps(record, allow_nan=False) + "\n")
            epochs.flush()
            log({
                "direct/epoch": epoch,
                "direct/train_weighted_loss": train_loss,
                **{f"direct/validation_{metric}": validation_scores[metric]
                   for metric in ("weighted_loss", "macro_f1", "balanced_accuracy")},
            })
            if validation_scores["macro_f1"] > best_score:
                best_score = validation_scores["macro_f1"]
                best_epoch = epoch
                best_state = deepcopy(model.state_dict())
                best_validation = validation_scores
                best_probabilities = probabilities

    model.load_state_dict(best_state)
    best_train, _ = _evaluate(model, x[:n_train], grid[:n_train], train_targets, weights)
    input_name = "current_spatial"
    with (output / checkpoint).open("xb") as handle:
        torch.save({
            "arm": "direct", "input": input_name, "input_dim": 2 * pilot.FEATURE_DIM,
            "hidden_dim": pilot.HIDDEN_DIM, "dropout": pilot.DROPOUT,
            "class_order": best_validation["class_order"], "seed": seed,
            "epoch": best_epoch, "model_state_dict": best_state,
        }, handle)
    return {
        "input": input_name, "best_epoch": best_epoch, "checkpoint": checkpoint,
        "epochs_file": epochs_file, "train": best_train, "validation": best_validation,
    }, best_probabilities
