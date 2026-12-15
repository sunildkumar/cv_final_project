"""Evaluate predicted global future features on the matched bottle stream pilot."""

from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import bottle_stream_fit as pilot
from .bottle_stream import Target, stream_classification_metrics


class _FrozenOracle(nn.Sequential):
    def forward(self, current: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        return super().forward(torch.cat((current, future), dim=1))


def load_oracle(path: Path) -> nn.Module:
    """Load the D7 classifier on CPU for already standardized paired inputs."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        checkpoint.get("arm") != "D7"
        or checkpoint.get("input") != "oracle"
        or checkpoint.get("input_dim") != 2 * pilot.FEATURE_DIM
        or checkpoint.get("hidden_dim") != pilot.HIDDEN_DIM
        or checkpoint.get("dropout") != pilot.DROPOUT
        or checkpoint.get("class_order") != [target.name.lower() for target in Target]
    ):
        raise ValueError("expected a bottle stream D7 oracle checkpoint")

    with torch.random.fork_rng(devices=[]):
        model = _FrozenOracle(
            nn.Linear(2 * pilot.FEATURE_DIM, pilot.HIDDEN_DIM, device="cpu"),
            nn.GELU(),
            nn.Dropout(pilot.DROPOUT),
            nn.Linear(pilot.HIDDEN_DIM, pilot.CLASSES, device="cpu"),
        )
    model.load_state_dict(checkpoint["model_state_dict"])
    _check_normalization(checkpoint["mean"].numpy(), checkpoint["scale"].numpy())
    model.register_buffer("mean", checkpoint["mean"])
    model.register_buffer("scale", checkpoint["scale"])
    return model.requires_grad_(False).eval()


def _check_normalization(mean, scale):
    if any(
        values.shape != (pilot.FEATURE_DIM,) or values.dtype != np.float32
        or not np.isfinite(values).all()
        for values in (mean, scale)
    ) or np.any(scale <= 0):
        raise ValueError("expected valid float32 pilot normalization statistics")


@torch.no_grad()
def _score_frozen(oracle, current, predicted, target, weights):
    classes = []
    numerator = 0.0
    for batch in pilot._batches(torch.arange(len(target), device="cpu")):
        logits = oracle(current[batch], predicted[batch])
        if logits.shape != (len(batch), pilot.CLASSES) or not torch.isfinite(logits).all():
            raise ValueError("invalid frozen oracle logits")
        numerator += F.cross_entropy(logits, target[batch], weight=weights, reduction="sum").item()
        classes.append(logits.argmax(dim=1).numpy())
    classes = np.concatenate(classes)
    metrics = stream_classification_metrics(target.numpy(), classes)
    metrics["weighted_loss"] = numerator / weights[target].sum().item()
    return metrics, classes


def evaluate(
    x: torch.Tensor,
    predicted: torch.Tensor,
    arrays: Mapping[str, np.ndarray],
    oracle: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    output: Path,
    log: Callable[[dict], None],
    mean: np.ndarray,
    scale: np.ndarray,
    *,
    seed: int = pilot.SEED,
) -> dict:
    """Fit a fresh classifier and score the fixed D7 on standardized forecast rows.

    Each feature tensor follows pilot row order, with matched training rows
    followed by matched validation rows. Both tensors use the pilot's train
    current feature statistics.
    """
    train, validation = pilot._matched_label_rows(arrays)
    n_train = len(train)
    shape = (n_train + len(validation), pilot.FEATURE_DIM)
    for features in (x, predicted):
        if (
            features.shape != shape or features.dtype != torch.float32
            or features.device.type != "cpu" or not torch.isfinite(features).all()
        ):
            raise ValueError(f"expected finite, standardized CPU float32 features of shape {shape}")
    _check_normalization(mean, scale)
    if isinstance(oracle, _FrozenOracle) and (
        not np.array_equal(mean, oracle.mean.numpy())
        or not np.array_equal(scale, oracle.scale.numpy())
    ):
        raise ValueError("feature normalization differs from the frozen D7 checkpoint")

    targets = tuple(
        torch.from_numpy(arrays["target"][rows].astype(np.int64))
        for rows in (train, validation)
    )
    counts = np.bincount(targets[0].numpy(), minlength=pilot.CLASSES)
    if (counts == 0).any():
        raise ValueError("matched training windows must contain all three classes")
    weights = torch.from_numpy((n_train / (pilot.CLASSES * counts)).astype(np.float32))
    x, predicted = x.detach(), predicted.detach()
    training_inputs = x[:n_train], predicted[:n_train]
    validation_inputs = x[n_train:], predicted[n_train:]
    frozen, frozen_classes = _score_frozen(oracle, *validation_inputs, targets[1], weights)
    log({f"transfer_frozen/validation_{metric}": frozen[metric]
         for metric in ("weighted_loss", "macro_f1", "balanced_accuracy")})

    output = Path(output)
    epochs_file = "transfer-epochs.jsonl"
    with (output / epochs_file).open("x") as epochs:
        fresh, probabilities = pilot._fit_arm(
            "transfer_fresh", training_inputs, validation_inputs, targets, weights,
            (mean, scale), output, epochs, log, input_name="predicted_future", seed=seed,
        )
    validation_file = "validation.npz"
    with (output / validation_file).open("xb") as handle:
        np.savez_compressed(
            handle, row=validation, target=arrays["target"][validation],
            scene=arrays["scene"][validation], fresh=probabilities.argmax(axis=1),
            frozen=frozen_classes,
        )
    return {
        "fresh": fresh,
        "frozen": {"validation": frozen},
        "epochs_file": epochs_file,
        "validation_predictions_file": validation_file,
    }
