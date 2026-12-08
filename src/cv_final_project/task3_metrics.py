"""Window classification and per-offset future embedding metrics."""

import numpy as np
import torch
from torch.nn import functional as F

from .libero_train import average_precision
from .task3_data import CLIP, OFFSETS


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


def future_errors(x, lengths, future):
    """Return valid clip pairs only. Follow-up availability is independent of BCE censoring."""
    steps = torch.arange(x.size(1), device=x.device)
    for head, offset in enumerate(OFFSETS):
        valid = steps[None, offset:] < lengths[:, None]
        current, target = x[:, :-offset][valid], x[:, offset:][valid]
        prediction = future[:, :-offset, head][valid]
        yield offset, (prediction - target).square().mean(-1), (
            (current - target).square().mean(-1), F.cosine_similarity(prediction, target),
            F.cosine_similarity(current, target))


class Epoch:
    def __init__(self):
        self.windows = []
        self.totals = {offset: np.zeros(5) for offset in OFFSETS}
        self.bce_sum = 0.0

    def step(self, batch, logits, future, pos_weight, weight):
        mask = batch["valid"]
        y, z = batch["y"][mask], logits[mask]
        bce = F.binary_cross_entropy_with_logits(z, y, pos_weight=pos_weight, reduction="sum")
        self.bce_sum += bce.detach().item()
        scores = z.detach().sigmoid().cpu().tolist()
        indices = mask.nonzero().cpu().tolist()
        self.windows.extend((batch["episode"][i], (t + 1) * CLIP - 1, int(label), score)
                            for (i, t), label, score in zip(indices, y.cpu().tolist(), scores, strict=True))
        loss = bce / max(1, y.numel())
        if future is not None:
            errors = []
            for offset, mse, diagnostics in future_errors(batch["x"], batch["length"], future):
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
        result["weighted_bce"] = self.bce_sum / len(self.windows)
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
