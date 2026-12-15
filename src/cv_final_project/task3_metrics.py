"""Window classification and per-offset future embedding metrics."""

import numpy as np
import torch
from torch.nn import functional as F

from .libero_train import average_precision
from .task3_data import CLIP, OFFSETS, TIMEOUT_CUTOFFS, TIMEOUT_STEPS


def operating_points(y, scores):
    """One point per distinct score, sorted by descending threshold."""
    y, scores = np.asarray(y), np.asarray(scores)
    if y.shape != scores.shape or y.ndim != 1 or set(y.tolist()) != {0, 1} or not np.isfinite(scores).all():
        raise ValueError("need both classes and finite aligned scores")
    order = np.argsort(-scores)
    ranked = scores[order]
    ends = np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True])
    tp = y[order].cumsum()[ends]
    fp = ends + 1 - tp
    recall = tp / y.sum()
    specificity = 1 - fp / (len(y) - y.sum())
    return dict(threshold=ranked[ends], precision=tp / (ends + 1), recall=recall,
                balanced_accuracy=(recall + specificity) / 2)


def select_threshold(y, scores):
    curve = operating_points(y, scores)
    return float(curve["threshold"][curve["balanced_accuracy"].argmax()])


def classification(y, scores, threshold):
    y, scores = np.asarray(y), np.asarray(scores)
    predicted = scores >= threshold
    recall = predicted[y == 1].mean()
    specificity = (~predicted[y == 0]).mean()
    return dict(ap=average_precision(y, scores), threshold=float(threshold),
                windows=len(y), positives=int(y.sum()), accuracy=float((predicted == y).mean()),
                precision=float(y[predicted].mean()) if predicted.any() else 0.0,
                recall=float(recall), specificity=float(specificity),
                balanced_accuracy=float((recall + specificity) / 2),
                brier=float(np.mean((scores - y) ** 2)))


def auroc(y, scores):
    """Probability of ranking a positive above a negative, giving ties half credit."""
    _, groups = np.unique(scores, return_inverse=True)
    positives = np.bincount(groups, weights=y)
    negatives = np.bincount(groups, weights=1 - y)
    pairs = positives.sum() * negatives.sum()
    if not pairs:
        raise ValueError("AUROC needs both classes")
    return float(positives @ (negatives.cumsum() - 0.5 * negatives) / pairs)


def cutoff_metrics(windows, clock=None, thresholds=None):
    """Score each fixed elapsed time independently. Freeze thresholds on validation."""
    _, cutoffs, labels, predictions = zip(*windows)
    cutoffs, labels = np.asarray(cutoffs), np.asarray(labels)
    sources = {"model": np.asarray(predictions)}
    if clock is not None:
        sources["clock"] = clock
    results, selected = {}, {}
    for frame in TIMEOUT_CUTOFFS:
        key = str(frame)
        mask = cutoffs == frame
        y = labels[mask]
        results[key], selected[key] = {}, {}
        for source, values in sources.items():
            scores = values[mask]
            if thresholds is not None:
                threshold = thresholds[key][source]
            elif clock is not None:
                threshold = select_threshold(y, scores)
            else:
                threshold = 0.5
            selected[key][source] = threshold
            metrics = classification(y, scores, threshold)
            metrics.update(auroc=auroc(y, scores), prevalence=float(y.mean()))
            prefix = "clock_" if source == "clock" else ""
            results[key].update({prefix + k: v for k, v in metrics.items()})
    summary = {}
    for prefix in (["", "clock_"] if clock is not None else [""]):
        for metric in ("ap", "auroc", "balanced_accuracy"):
            summary[prefix + "mean_" + metric] = float(np.mean(
                [row[prefix + metric] for row in results.values()]))
    return results, selected, summary


def future_errors(x, lengths, future, *, early_only=False, offsets=OFFSETS):
    """Return valid clip pairs only. Follow-up availability is independent of BCE censoring."""
    steps = torch.arange(x.size(1), device=x.device)
    for head, offset in enumerate(offsets):
        valid = steps[None, offset:] < lengths[:, None]
        if early_only:
            valid = valid[:, :TIMEOUT_STEPS]
        width = valid.size(1)
        current, target = x[:, :width][valid], x[:, offset:offset + width][valid]
        prediction = future[:, :width, head][valid]
        yield offset, (prediction - target).square().mean(-1), (
            (current - target).square().mean(-1), F.cosine_similarity(prediction, target),
            F.cosine_similarity(current, target))


class Epoch:
    def __init__(self, offsets=OFFSETS):
        self.windows = []
        self.totals = {offset: np.zeros(5) for offset in offsets}
        self.bce_sum = 0.0
        self.denominator = 0

    def step(self, batch, logits, future, pos_weight, weight, *, early_only=False):
        mask = batch["valid"][:, :logits.size(1)]
        y, z = batch["y"][:, :logits.size(1)][mask], logits[mask]
        weights = None
        denominator = y.numel()
        if "weights" in batch:
            weights = batch["weights"][mask]
            denominator = logits.size(0)
        bce = F.binary_cross_entropy_with_logits(z, y, weight=weights, pos_weight=pos_weight, reduction="sum")
        self.denominator += denominator
        self.bce_sum += bce.detach().item()
        scores = z.detach().sigmoid().cpu().tolist()
        indices = mask.nonzero().cpu().tolist()
        self.windows.extend((batch["episode"][i], (t + 1) * CLIP - 1, int(label), score)
                            for (i, t), label, score in zip(indices, y.cpu().tolist(), scores, strict=True))
        loss = bce / max(1, denominator)
        if future is not None:
            errors = []
            for offset, mse, diagnostics in future_errors(
                    batch["x"], batch["length"], future, early_only=early_only, offsets=self.totals):
                if mse.numel():
                    errors.append(mse)
                    sums = [v.detach().sum().item() for v in (mse, *diagnostics)]
                    self.totals[offset] += [len(mse), *sums]
            if errors:
                loss = loss + weight * torch.cat(errors).mean()
        return loss

    def labels_scores(self):
        if not self.windows:
            raise ValueError("no eligible classification windows")
        _, _, labels, scores = zip(*self.windows)
        return np.asarray(labels), np.asarray(scores)

    def metrics(self, weight, threshold=0.5):
        result = classification(*self.labels_scores(), threshold)
        result["weighted_bce"] = self.bce_sum / self.denominator
        result["loss"] = result["weighted_bce"]
        if weight:
            for offset, totals in self.totals.items():
                count = totals[0]
                if not count:
                    continue
                mse, baseline, cosine, baseline_cosine = totals[1:] / count
                prefix = f"future_{offset}_"
                result.update({prefix + "pairs": int(count), prefix + "mse": mse,
                               prefix + "persistence_mse": baseline, prefix + "cosine": cosine,
                               prefix + "persistence_cosine": baseline_cosine})
                if baseline:
                    result[prefix + "skill"] = 1 - mse / baseline
            count, error = sum(self.totals.values())[:2]
            if not count:
                raise ValueError("no valid future targets")
            result["future_mse"] = error / count
            result["loss"] += weight * result["future_mse"]
        return result
