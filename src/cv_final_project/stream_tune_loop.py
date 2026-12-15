"""Device-resident fitting and evaluation for matched stream candidates."""

from copy import deepcopy
from math import isfinite

import torch
from torch.nn import functional as F

from .bottle_stream import Target, stream_classification_metrics

EVAL_BATCH_SIZE = 1024


def class_weights(labels):
    """Return inverse training frequencies in stream class order.

    Use the singleton weight for an absent class so held-out examples of that
    class still contribute to cross-entropy.
    """
    counts = torch.bincount(labels, minlength=len(Target))
    return len(labels) / (len(Target) * counts.clamp_min(1).float())


def _batch(data, rows):
    current, second, target = data[:3]
    return current[rows], None if second is None else second[rows].float(), target[rows]


def _eval_rows(size):
    for start in range(0, size, EVAL_BATCH_SIZE):
        yield slice(start, min(start + EVAL_BATCH_SIZE, size))


def _classification_metrics(labels, predicted):
    metrics = stream_classification_metrics(labels.cpu().numpy(), predicted.cpu().numpy())
    return {
        "macro_f1": metrics["macro_f1"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "failure_precision": metrics["precision"][Target.FAIL],
        "failure_recall": metrics["recall"][Target.FAIL],
    }


@torch.no_grad()
def score(model, data, weights):
    """Return weighted cross-entropy, stream metrics, and device probabilities."""
    model.eval()
    labels = data[2]
    if not len(labels):
        raise ValueError("classifier scoring requires nonempty data")
    total_loss = labels.new_zeros((), dtype=torch.float32)
    probabilities = []
    for rows in _eval_rows(len(labels)):
        x, second, target = _batch(data, rows)
        logits = model(x, second)
        total_loss += F.cross_entropy(logits, target, weight=weights, reduction="sum")
        probabilities.append(logits.softmax(dim=-1))
    probabilities = torch.cat(probabilities)
    metrics = _classification_metrics(labels, probabilities.argmax(dim=-1))
    metrics["loss"] = (total_loss / weights[labels].sum()).item()
    return metrics, probabilities


@torch.no_grad()
def _score_predictor(model, data, oracle, beta):
    model.eval()
    size = len(data[0])
    totals = data[0].new_zeros(4, dtype=torch.float32)
    latent = totals.new_zeros(())
    downstream_predictions = []
    for rows in _eval_rows(size):
        x, grid, future = _batch(data, rows)
        prediction = model.predict(x, grid=grid)
        if getattr(model, "kind", None) == "cvae":
            reconstruction, kl = model.model.components(x, future)
            latent += kl * len(x)
            totals[0] += (reconstruction + beta * kl) * len(x)
        else:
            totals[0] += model.loss(x, future, grid=grid, oracle=oracle, beta=beta) * len(x)
        totals[1] += F.mse_loss(prediction, future) * len(x)
        if oracle is not None:
            actual_logits = oracle(x, future)
            forecast_logits = oracle(x, prediction)
            totals[2] += F.kl_div(
                forecast_logits.log_softmax(dim=-1),
                actual_logits.softmax(dim=-1),
                reduction="sum",
            )
            forecast_classes = forecast_logits.argmax(dim=-1)
            totals[3] += (actual_logits.argmax(dim=-1) != forecast_classes).sum()
            downstream_predictions.append(forecast_classes)
    loss, mse, oracle_kl, disagreement = (totals / size).tolist()
    metrics = {"loss": loss, "mse": mse}
    if getattr(model, "kind", None) == "cvae":
        metrics["latent_kl"] = (latent / size).item()
    if oracle is not None:
        metrics.update(oracle_kl=oracle_kl, oracle_disagreement=disagreement)
        if len(data) == 4:
            downstream = _classification_metrics(data[3], torch.cat(downstream_predictions))
            metrics.update(downstream)
    return metrics


def fit(model, train, val, cfg, *, predictor, oracle=None, epochs=20, fixed=False, log=None):
    """Fit a caller-initialized model and restore the selected epoch.

    Data tuples contain current features, optional second inputs, and targets.
    Predictor tuples can also include true stream labels for downstream scoring.
    Fixed fits select the final epoch and can omit validation.
    """
    if epochs < 1 or cfg.get("batch", 256) < 1:
        raise ValueError("epochs and batch size must be positive")
    if not len(train[0]) or (val is not None and not len(val[0])):
        raise ValueError("training and supplied validation data must be nonempty")
    if val is None and not fixed:
        raise ValueError("validation data is required for checkpoint selection")

    device = train[0].device
    cuda_devices = [device.index] if device.type == "cuda" else []
    generator = torch.Generator(device=device).manual_seed(cfg["seed"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    weights = None if predictor else class_weights(train[2])
    beta = cfg.get("beta", 0.0)
    batch_size = cfg.get("batch", 256)
    if isinstance(oracle, torch.nn.Module):
        oracle.eval()

    history = []
    best_epoch = 0
    best_value = float("-inf")
    best_state = None
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(cfg["seed"])
        if cuda_devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(cfg["seed"])
        for epoch in range(1, epochs + 1):
            model.train()
            training_loss = train[0].new_zeros((), dtype=torch.float32)
            order = torch.randperm(len(train[0]), generator=generator, device=device)
            for rows in order.split(batch_size):
                x, second, target = _batch(train, rows)
                optimizer.zero_grad(set_to_none=True)
                if predictor:
                    loss = model.loss(x, target, grid=second, oracle=oracle, beta=beta)
                else:
                    loss = F.cross_entropy(model(x, second), target, weight=weights)
                loss.backward()
                optimizer.step()
                training_loss += loss.detach()
            if not isfinite(training_loss.item()):
                raise ValueError(f"nonfinite stream training loss at epoch {epoch}")

            record = {"epoch": epoch}
            for split, data in (("train", train), ("val", val)):
                if data is None:
                    continue
                if predictor:
                    metrics = _score_predictor(model, data, oracle, beta)
                else:
                    metrics, _ = score(model, data, weights)
                if not all(isfinite(metric) for metric in metrics.values()):
                    raise ValueError(f"nonfinite stream {split} metrics at epoch {epoch}")
                record.update({f"{split}_{key}": value for key, value in metrics.items()})

            if not fixed:
                selection_value = -record["val_mse"] if predictor else record["val_macro_f1"]
                if selection_value > best_value:
                    best_epoch = epoch
                    best_value = selection_value
                    best_state = deepcopy(model.state_dict())
            history.append(record)
            if log is not None:
                log(record)

    if fixed:
        best_epoch = epochs
    else:
        model.load_state_dict(best_state)
    return best_epoch, history
