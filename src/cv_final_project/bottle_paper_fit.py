"""Fit paired bottle latest-frame and supervised-backbone controls."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F
import wandb

from . import bottle_stream_fit as pilot_fit
from .bottle_paper_cache import COUNTS, INDEX, LABELS, load_cohort, verify
from .bottle_stream import stream_classification_metrics
from .bottle_stream_direct import _DirectClassifier, fit_direct
from .video.bottle_oracle_cache import write_json


def released_features(raw, meta, name):
    record = meta["representations"][name]
    return np.load(verify(raw / "pooled" / record["path"], record["sha256"]), mmap_mode="r")


def repeated_features(repeat, rows):
    spatial = np.empty((len(rows), 16 * 1024), dtype=np.float32)
    seen = np.zeros(len(rows), dtype=bool)
    receipts = []
    for shard in (0, 1):
        directory = repeat / f"extract-{shard}"
        if not (directory / "finish").read_text().startswith("exit=0 "):
            raise ValueError(f"incomplete repeated-frame extraction: {directory}")
        receipt = json.loads((directory / "cache.json").read_text())
        if (receipt["shard"] != shard or receipt["mode"] != "extract"
                or receipt["labels_sha256"] != LABELS or receipt["pooled_index_sha256"] != INDEX
                or receipt["row_sha256"] != hashlib.sha256(rows.tobytes()).hexdigest()):
            raise ValueError(f"repeated-frame extraction identity mismatch: {directory}")
        positions = np.load(verify(directory / "positions.npy", receipt["positions_sha256"]))
        if (positions.ndim != 1 or positions.dtype != np.int64
                or np.any((positions < 0) | (positions >= len(rows)))
                or len(np.unique(positions)) != len(positions)
                or seen[positions].any()):
            raise ValueError(f"invalid or duplicate repeated-frame positions: {directory}")
        features = np.load(verify(directory / "spatial.npy", receipt["spatial_sha256"]), mmap_mode="r")
        if features.shape != (len(positions), spatial.shape[1]) or features.dtype != spatial.dtype:
            raise ValueError(f"invalid repeated-frame feature geometry: {directory}")
        spatial[positions] = features
        seen[positions] = True
        receipts.append(receipt)
    if not seen.all():
        raise ValueError("repeated-frame features do not cover the matched cohort")
    return spatial, receipts


def prep(raw, pilot, architecture, variant, repeat):
    meta, labels, rows = load_cohort(raw, pilot)
    cur = labels["current"][rows]
    n = COUNTS[0]
    receipts = []
    if variant == "latest":
        spatial, receipts = repeated_features(repeat, rows)
        features = spatial.reshape(len(rows), 16, 1024).mean(axis=1, dtype=np.float32)
        cur = np.arange(len(rows))
    else:
        features = released_features(raw, meta, "global")
        spatial = released_features(raw, meta, "4x4") if architecture == "direct" else None
    norm = pilot_fit._normalization(features, cur[:n])
    current = pilot_fit._standardize(features, cur, *norm)
    grid, grid_norm = None, None
    if architecture == "direct":
        grid_norm = pilot_fit._normalization(spatial, cur[:n])
        grid = pilot_fit._standardize(spatial, cur, *grid_norm).reshape(len(rows), 16, 1024)
    future = None
    if variant == "forecast-budget":
        future = pilot_fit._standardize(features, labels["future"][rows], *norm)
    return rows, labels, current, grid, future, norm, grid_norm, receipts


def objective(backbone, head, current, grid, target, weights):
    spatial = backbone.predict(current, grid) if backbone is not None else grid
    if head is None:
        loss = F.mse_loss(spatial, target)
        return loss, loss.item() * len(target), None
    logits = head(torch.cat((current, spatial), dim=1))
    total = F.cross_entropy(logits, target, weight=weights, reduction="sum")
    return total / weights[target].sum(), total.item(), logits


def eval_stage(backbone, head, x, grid, target, weights):
    if backbone is not None:
        backbone.eval()
    if head is not None:
        head.eval()
    totals, probs = 0.0, []
    with torch.no_grad():
        for batch in pilot_fit._batches(torch.arange(len(target), device="cpu")):
            _, total, logits = objective(backbone, head, x[batch], grid[batch], target[batch], weights)
            totals += total
            if logits is not None:
                probs.append(logits.softmax(dim=1).cpu().numpy())
    if head is None:
        return {"mse": totals / len(target)}, None
    probability = np.concatenate(probs)
    metrics = stream_classification_metrics(target.cpu().numpy(), probability.argmax(axis=1))
    return dict(metrics, weighted_loss=totals / weights[target].sum().item()), probability


def train_stage(backbone, head, x, grid, target, weights, n, seed, epochs, output, stage, log):
    started = monotonic()
    torch.cuda.reset_peak_memory_stats()
    params = tuple(
        value for model in (backbone, head) if model is not None for value in model.parameters()
    )
    initial = [p.detach().clone() for p in params]
    optim = torch.optim.AdamW(
        params, lr=pilot_fit.LEARNING_RATE, weight_decay=pilot_fit.WEIGHT_DECAY, fused=False,
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    torch.cuda.manual_seed(seed)
    best, state, updates = -1.0, None, 0
    order_hash = hashlib.sha256()
    denominator = n if head is None else weights[target[:n]].sum().item()
    with (output / f"{stage}.jsonl").open("x") as history:
        for epoch in range(1, epochs + 1):
            if backbone is not None:
                backbone.train()
            if head is not None:
                head.train()
            order = torch.randperm(n, generator=generator, device="cpu")
            order_hash.update(order.numpy().tobytes())
            numerator = 0.0
            for batch in pilot_fit._batches(order):
                loss, total, _ = objective(backbone, head, x[batch], grid[batch], target[batch], weights)
                if not torch.isfinite(loss):
                    raise ValueError(f"nonfinite {stage} loss at epoch {epoch}")
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
                updates += 1
                numerator += total
            validation, _ = eval_stage(backbone, head, x[n:], grid[n:], target[n:], weights)
            record = dict(epoch=epoch, train_loss=numerator / denominator, validation=validation)
            history.write(json.dumps(record, allow_nan=False) + "\n")
            history.flush()
            log({f"{stage}/epoch": epoch, f"{stage}/train_loss": record["train_loss"],
                 **{f"{stage}/validation_{k}": v for k, v in validation.items()
                    if k in ("mse", "weighted_loss", "macro_f1", "balanced_accuracy")}})
            if stage == "stage-two" and validation["macro_f1"] > best:
                best = validation["macro_f1"]
                state = deepcopy(head.state_dict())
                best_epoch = epoch
    if not all(torch.isfinite(p).all() for p in params):
        raise ValueError(f"nonfinite parameters in {stage}")
    if not any(not torch.equal(p, before) for p, before in zip(params, initial, strict=True)):
        raise ValueError(f"no parameters updated in {stage}")
    if state is not None:
        head.load_state_dict(state)
    validation, probability = eval_stage(backbone, head, x[n:], grid[n:], target[n:], weights)
    return dict(
        validation=validation, epochs=epochs, selected_epoch=best_epoch if state is not None else epochs,
        trainable_parameters=sum(p.numel() for p in params), updates=updates, samples=n * epochs,
        gpu_seconds=monotonic() - started, cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        train_order_sha256=order_hash.hexdigest(),
    ), probability


def fit_budget(condition, x, grid, future, labels, weights, n, seed, epochs, output, log):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    x, grid, labels, weights = (value.to(device) for value in (x, grid, labels, weights))
    model = _DirectClassifier(seed).to(device)
    backbone = model.transformer
    budget_forecast = condition == "forecast-budget"
    target = future.to(device) if budget_forecast else labels
    head = None if budget_forecast else model.head
    stage1, _ = train_stage(backbone, head, x, grid, target, weights, n, seed, epochs,
                            output, "stage-one", log)
    del target
    backbone.requires_grad_(False).eval()
    before = deepcopy(backbone.state_dict())
    t0 = monotonic()
    with torch.no_grad():
        batches = (
            batch
            for split in (torch.arange(n, device="cpu"), torch.arange(n, len(x), device="cpu"))
            for batch in pilot_fit._batches(split)
        )
        transformed = torch.cat([backbone.predict(x[batch], grid[batch]) for batch in batches])
        if not torch.isfinite(transformed).all():
            raise ValueError("nonfinite frozen backbone features")
    torch.cuda.synchronize()
    handoff = monotonic() - t0
    # The new instance resets the head seed exactly as in the archived classifier.
    model.head = _DirectClassifier(seed).head.to(device)
    stage2, probability = train_stage(None, model.head, x, transformed, labels, weights,
                                     n, seed, epochs, output, "stage-two", log)
    for key, value in backbone.state_dict().items():
        if not torch.equal(value, before[key]):
            raise ValueError("stage two changed the frozen backbone")
    checkpoint = output / "selected.pt"
    torch.save({"seed": seed, "state": model.state_dict(), "epoch": stage2["selected_epoch"]}, checkpoint)
    reloaded = _DirectClassifier(seed).to(device)
    reloaded.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["state"])
    _, replay = eval_stage(reloaded.transformer, reloaded.head, x[n:], grid[n:], labels[n:], weights)
    np.testing.assert_array_equal(replay, probability)
    return dict(
        validation=stage2["validation"], stage_one=stage1, stage_two=stage2,
        backbone_materialization_seconds=handoff, deployed_parameters=sum(p.numel() for p in model.parameters()),
        checkpoint_replay_bitwise=True,
    ), probability


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "pilot", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("variant", choices=("clip", "latest", "direct-budget", "forecast-budget"))
    p.add_argument("architecture", choices=("current", "direct"))
    p.add_argument("seed", choices=(2026, 2027, 2028), type=int)
    p.add_argument("--repeat", type=Path)
    p.add_argument("--archived", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    budget = a.variant.endswith("-budget")
    if (budget and a.architecture != "direct") or (a.smoke and not budget):
        p.error("budget fits require the direct architecture; smoke applies to budget fits")
    if a.variant == "latest" and a.repeat is None:
        p.error("latest fits require --repeat")
    a.output.mkdir(parents=True, exist_ok=budget)
    rows, labels, x, grid, future, norm, grid_norm, receipts = prep(
        a.raw, a.pilot, a.architecture, a.variant, a.repeat,
    )
    n = COUNTS[0]
    target = torch.from_numpy(labels["target"][rows].astype(np.int64))
    counts = np.bincount(target[:n].numpy(), minlength=3)
    if not counts.all():
        raise ValueError("all three classes are needed in training")
    weights = torch.from_numpy((n / (3 * counts)).astype(np.float32))
    if a.smoke:
        # Use one full batch at each split, retaining the full-train normalizer and weights.
        batch = pilot_fit.BATCH_SIZE
        pick = np.r_[0:batch, n:n + batch]
        x, grid, target = x[pick], grid[pick], target[pick]
        if future is not None:
            future = future[pick]
        n = batch
    epochs = 1 if a.smoke else pilot_fit.EPOCHS
    config = dict(
        variant=a.variant, architecture=a.architecture, seed=a.seed, smoke=a.smoke, epochs=epochs,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        train_windows=n, validation_windows=len(target)-n, labels_sha256=LABELS, pooled_index_sha256=INDEX,
        repeated_receipts=receipts, optimizer="AdamW", batch=pilot_fit.BATCH_SIZE,
        lr=pilot_fit.LEARNING_RATE, weight_decay=pilot_fit.WEIGHT_DECAY, head_dropout=pilot_fit.DROPOUT,
        class_weights=weights.tolist(), class_counts=counts.tolist(), torch=torch.__version__,
        numpy=np.__version__, device="cuda:0" if budget else "cpu",
        stage_one_selection="last epoch" if budget else None, classifier_selection="earliest max macro-F1",
    )
    write_json(a.output / "config.json", config)
    if grid_norm is not None:
        np.savez(a.output / "normalization.npz", mean=norm[0], scale=norm[1],
                 grid_mean=grid_norm[0], grid_scale=grid_norm[1])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"fit-{a.architecture}-bottle-{a.variant}{'-smoke' if a.smoke else ''}-seed{a.seed}-{stamp}"
    with wandb.init(entity="cv-final-project", project="libero-forecasting", name=name,
                    config=config, dir=str(a.output), mode="online") as run:
        start = monotonic()
        if budget:
            scores, prob = fit_budget(a.variant, x, grid, future, target, weights,
                                      n, a.seed, epochs, a.output, run.log)
        elif a.architecture == "direct":
            scores, prob = fit_direct(x, grid, target, n, a.seed, a.output, run.log)
        else:
            with (a.output / "current.jsonl").open("x") as history:
                scores, prob = pilot_fit._fit_arm(
                    "current", (x[:n],), (x[n:],), (target[:n], target[n:]), weights,
                    norm, a.output, history, run.log, input_name="current", seed=a.seed,
                )
        result = dict(fresh=scores, url=run.url, seconds=monotonic() - start)
        if not a.smoke:
            validation = rows[COUNTS[0]:]
            archive = dict(row=validation, scene=labels["scene"][validation],
                           target=target[n:].numpy(), fresh=prob.argmax(1), probability=prob)
            np.savez(a.output / "validation.npz", **archive)
            if a.archived is not None:
                with np.load(a.archived / "validation.npz", allow_pickle=False) as old:
                    for key in ("row", "scene", "target"):
                        np.testing.assert_array_equal(old[key], archive[key])
                    result["archived_label_agreement"] = float(np.mean(old["fresh"] == archive["fresh"]))
        run.summary["validation_macro_f1"] = scores["validation"]["macro_f1"]
        write_json(a.output / "results.json", result)


if __name__ == "__main__":
    main()
