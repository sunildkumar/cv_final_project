"""Lightning training and gated CPU/GPU scoring for the moderate raw-token comparison."""
import argparse
import csv
import hashlib
import json
import time
import math
import os
from pathlib import Path
import random
import subprocess
from uuid import uuid4

import lightning.pytorch as pl
from lightning.pytorch.loggers import CSVLogger, WandbLogger
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .raw_stage import load_means
from .raw_tokens import Clips, PooledHead, TokenHead, examples, release_pages, shared_digest
from .task3_data import inventory
from .task3_monitor import alert_threshold, forecast_metrics, monitor_rows
from .video.collection import digest

SEED = 2026
COHORT = {"train": 667, "val": 145, "test": 142}


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def batch_losses(model, batch):
    x = batch["x"].float()
    logits, future = model(x)
    bce = F.binary_cross_entropy_with_logits(logits.float(), batch["label"].float(), reduction="none")
    weighted = bce * batch["weight"].float()
    if future is None:
        return logits, bce, weighted, None, None
    target = batch["future"].float()
    mask = batch["pair"]
    mse = (future.float() - target).square().mean((1, 2))[mask]
    persistence = (x - target).square().mean((1, 2))[mask]
    return logits, bce, weighted, mse, persistence


def gradient_probe(model, batch, coefficient, losses=batch_losses):
    """Isolate the shared first block. The final visual outputs do not feed final CLS."""
    _, _, weighted, mse, _ = losses(model, batch)
    params = list(model.probe().parameters())

    def gradient(loss, keep=False):
        return torch.cat([g.flatten() for g in torch.autograd.grad(loss, params, retain_graph=keep)])

    cls = gradient(weighted.mean(), mse is not None)
    result = {"probe_cls_norm": float(cls.norm())}
    if mse is not None:
        aux = gradient(mse.mean())
        result.update(probe_aux_norm=float(aux.norm()), probe_weighted_aux_norm=float(coefficient * aux.norm()),
                      probe_ratio=float(coefficient * aux.norm() / cls.norm().clamp_min(1e-12)),
                      probe_cosine=float(F.cosine_similarity(cls, aux, dim=0)))
    return result


def move(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


@torch.no_grad()
def evaluate(model, loader, device, context, onsets, threshold=None, deployment=None, horizon=64):
    model.eval()
    records = loader.dataset.records
    rows, errors, persistence = [], [], []
    for batch in loader:
        indices = batch["index"].tolist()
        with context():
            z, bce, weighted, mse, baseline = batch_losses(model, move(batch, device))
        for i, score, loss, wloss in zip(indices, z.float().sigmoid().tolist(), bce.tolist(),
                                          weighted.tolist(), strict=True):
            rows.append(dict(**records[i], score=score, bce=loss, weighted_bce=wloss))
        if mse is not None:
            errors.extend(mse.tolist())
            persistence.extend(baseline.tolist())
    observed = [r for r in rows if r["valid"]]
    windows = [(r["episode_id"], r["cutoff_frame"], r["label"], r["score"]) for r in observed]
    scores = [w[-1] for w in windows]
    if threshold is None:
        threshold = alert_threshold(windows, scores, onsets)
    result = {}
    for prefix, group in (("", observed), ("active_", rows)):
        w = [(r["episode_id"], r["cutoff_frame"], r["label"], r["score"]) for r in group]
        metrics, _, _ = forecast_metrics(w, [v[-1] for v in w], onsets, threshold, horizon)
        for key in ("ap", "preonset_ap", "windows", "positives", "preonset_windows",
                    "preonset_positives", "false_alarms", "success_false_alarm_rate",
                    "too_early", "timely", "late", "missed", "matched_time_ap", "threshold"):
            if key in metrics:
                result[prefix + key] = metrics[key]
    if deployment is not None:
        w = [(r["episode_id"], r["cutoff_frame"], r["label"], r["score"]) for r in rows]
        metrics, events, _ = forecast_metrics(w, [v[-1] for v in w], onsets, deployment, horizon)
        result.update({"deployment_" + k: v for k, v in metrics.items()})
        for frames in (16, 32, 48, 64):
            result[f"deployment_timely_ge_{frames}"] = sum(
                e["lead"] is not None and frames / 20 <= e["lead"] <= horizon / 20 for e in events.values())
    before = [r for r in observed if r["before"]]
    result.update(bce=float(np.mean([r["bce"] for r in observed])),
                  preonset_bce=float(np.mean([r["bce"] for r in before])),
                  weighted_bce=float(np.mean([r["weighted_bce"] for r in observed])))
    if errors:
        result.update(aux_pairs=len(errors), aux_mse=float(np.mean(errors)),
                      persistence_mse=float(np.mean(persistence)),
                      skill=float(1 - np.mean(errors) / np.mean(persistence)))
    return result, rows


def tiny_records(records, successes):
    rng = random.Random(SEED)
    positives = [r for r in records if r["valid"] and r["before"] and r["label"]]
    negatives = [r for r in records if r["valid"] and r["episode_id"] in successes]
    return rng.sample(negatives, 32) + rng.sample(positives, 32)


def make_loader(dataset, args, shuffle=False):
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(args.seed), num_workers=args.workers,
                      persistent_workers=args.workers > 0, pin_memory=args.device == "gpu")


def make_model(arm, *, depth=2, dropout=.1, hidden=4528):
    if arm == "pooled":
        return PooledHead(depth=depth, dropout=dropout, hidden=hidden)
    return TokenHead(auxiliary=arm == "aux", depth=depth, dropout=dropout)


def check_extension(rows, labels, base_manifest, base_labels):
    """Keep the complete original cohort in order and append training scenes only."""
    base = inventory(base_manifest)
    metadata = lambda r: {k: v for k, v in r.items() if k != "path"}
    if list(map(metadata, rows[:len(base)])) != list(map(metadata, base)):
        raise ValueError("extension must preserve base metadata and order")
    before = {r["episode_id"]: r for r in map(json.loads, Path(base_labels).read_text().splitlines())}
    after = {r["episode_id"]: r for r in map(json.loads, Path(labels).read_text().splitlines())}
    if any(after.get(k) != v for k, v in before.items()):
        raise ValueError("changed original annotation")
    extra = rows[len(base):]
    if not extra:
        raise ValueError("empty extension")
    original_scenes = {r["scene_sha256"] for r in base}
    original_images = {r["initial_frame_sha256"] for r in base if "initial_frame_sha256" in r}
    scenes = {}
    for row in extra:
        scene = row["scene_id"]
        if (row["split"] != "train" or not 200 <= scene < 340
                or not row["episode_id"].startswith(f"task3-moderate-extra/scene-{scene:04d}/")
                or row["scene_sha256"] in original_scenes or row.get("initial_frame_sha256") in original_images
                or row["revision"] != base[0]["revision"]
                or scenes.setdefault(scene, row["scene_sha256"]) != row["scene_sha256"]):
            raise ValueError("invalid or overlapping added training scene")
    if len(set(scenes.values())) != len(scenes):
        raise ValueError("duplicated added scenes")


class Experiment(pl.LightningModule):
    def __init__(self, args, model, evaluations, probe):
        super().__init__()
        self.args, self.model, self.evaluations, self.probe = args, model, evaluations, probe
        self.best, self.best_epoch = -math.inf, -1
        self.norms, self.losses = [], []
        self.batch_ids = []

    losses_for_batch = staticmethod(batch_losses)

    def probe_metrics(self):
        return gradient_probe(self.model, move(self.probe, self.device), self.args.coefficient,
                              self.losses_for_batch)

    def evaluation(self, loader, onsets, context):
        values, rows = evaluate(self.model, loader, self.device, context, onsets, horizon=self.args.horizon_frames)
        values["loss"] = values["weighted_bce"] + self.args.coefficient * values.get("aux_mse", 0.)
        return values, rows

    def selection(self, metrics):
        key = "train_preonset_ap" if self.args.tiny else "val_preonset_ap"
        return key, metrics[key]

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        warmup = max(1, math.ceil(self.trainer.estimated_stepping_batches * .05))
        schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1., (i + 1) / warmup))
        return dict(optimizer=opt, lr_scheduler=dict(scheduler=schedule, interval="step"))

    def on_train_start(self):
        self.model.eval()
        with torch.enable_grad(), self.trainer.precision_plugin.forward_context():
            initial = self.probe_metrics()
        save(self.args.output / "initial.json", initial)
        for logger in self.loggers:
            logger.log_metrics({"initial_" + k: v for k, v in initial.items()}, step=0)
        self.model.train()
        # Rewind after construction of the optional extra head. Loader RNG is separate.
        torch.manual_seed(self.args.seed)

    def on_train_epoch_start(self):
        self.started = time.perf_counter()
        self.start_weights = torch.cat([p.detach().flatten() for p in self.model.probe().parameters()])
        self.rng = hashlib.sha256()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def training_step(self, batch, batch_idx):
        state = torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else torch.get_rng_state()
        self.rng.update(state.cpu().numpy().tobytes())
        _, _, weighted, mse, _ = self.losses_for_batch(self.model, batch)
        loss = weighted.mean()
        if mse is not None and mse.numel():
            loss = loss + self.args.coefficient * mse.mean()
        self.losses.append(loss.detach())
        self.batch_ids.extend(batch["index"].tolist())
        return loss

    def on_before_optimizer_step(self, optimizer):
        norms = [p.grad.detach().norm() for p in self.model.parameters() if p.grad is not None]
        self.norms.append(torch.stack(norms).norm())

    def on_train_epoch_end(self):
        epoch = self.current_epoch + 1
        context = self.trainer.precision_plugin.forward_context
        self.model.eval()
        norms = torch.stack(self.norms)
        metrics = dict(epoch=epoch, step=self.global_step, lr=self.optimizers().param_groups[0]["lr"],
                       optimization_loss=float(torch.stack(self.losses).mean()),
                       grad_mean=float(norms.mean()), grad_max=float(norms.max()),
                       clipped_fraction=float((norms > 1).float().mean()))
        current = torch.cat([p.detach().flatten() for p in self.model.probe().parameters()])
        metrics["probe_relative_update"] = float((current - self.start_weights).norm() / self.start_weights.norm())
        order = hashlib.sha256(np.asarray(self.batch_ids, dtype="<i8").tobytes()).hexdigest()
        metrics["train_seconds"] = time.perf_counter() - self.started
        metrics["train_clips_per_second"] = len(self.batch_ids) / metrics["train_seconds"]
        self.losses.clear()
        self.norms.clear()
        self.batch_ids.clear()
        with torch.enable_grad(), context():
            metrics.update(self.probe_metrics())
        for split, (loader, onsets) in self.evaluations.items():
            values, rows = self.evaluation(loader, onsets, context)
            metrics.update({split + "_" + k: v for k, v in values.items()})
        metrics["epoch_seconds"] = time.perf_counter() - self.started
        if self.device.type == "cuda":
            metrics["peak_gpu_gib"] = torch.cuda.max_memory_allocated(self.device) / 2**30
        if not all(math.isfinite(v) for v in metrics.values()):
            raise ValueError("nonfinite optimization or evaluation metric")
        key, score = self.selection(metrics)
        out = self.args.output
        if score > self.best:
            self.best, self.best_epoch = score, epoch
            torch.save(self.model.state_dict(), out / "best.pt")
            write_csv(out / "predictions.csv", rows)
            save(out / "best.json", metrics)
        for logger in self.loggers:
            logger.log_metrics(metrics, step=self.global_step)
        with (out / "metrics.jsonl").open("a") as stream:
            print(json.dumps(dict(metrics, order_sha256=order, rng_sha256=self.rng.hexdigest()), allow_nan=False), file=stream)
        print(f"epoch {epoch} {key} {score:.5f} best {self.best:.5f} at {self.best_epoch}", flush=True)
        stop = not self.args.tiny and epoch - self.best_epoch >= self.args.patience
        if stop or epoch == self.args.epochs:
            torch.save(self.model.state_dict(), out / "last.pt")
            write_csv(out / "last_predictions.csv", rows)
            save(out / "last.json", metrics)
        self.trainer.should_stop = stop
        self.model.train()


def split_rows(rows, split):
    return [r for r in rows if r["split"] == split]


def onsets(rows, records):
    used = {r["episode_id"] for r in records}
    return {r["episode_id"]: r["onset"] for r in rows if r["episode_id"] in used}


def seal(args):
    """Only invoke after validation diagnostics approval. Never open held-out caches here."""
    hashes, configs, histories = {}, {}, {}
    for arm in ("raw", "aux", "pooled"):
        path = args.output / arm
        config = read(path / "config.json")
        selection = read(path / "selection.json")
        history = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
        if config["tiny"] or config["arm"] != arm:
            raise ValueError("expected complete production arms")
        best = max(history, key=lambda r: r["val_preonset_ap"])
        if (selection["epoch"] != best["epoch"] or selection["threshold"] != best["val_threshold"]
                or selection["checkpoint"] != digest(path / "best.pt")
                or selection["config"] != digest(path / "config.json")
                or selection["predictions"] != digest(path / "predictions.csv")):
            raise ValueError("selection changed")
        configs[arm], histories[arm] = config, history
        hashes[arm] = digest(path / "selection.json")
    for key in ("manifest_sha256", "labels_sha256", "seed", "epochs", "patience", "lr", "batch_size"):
        if len({c[key] for c in configs.values()}) != 1:
            raise ValueError(f"unmatched {key}")
    if configs["raw"]["shared_sha256"] != configs["aux"]["shared_sha256"]:
        raise ValueError("unmatched initial weights")
    for left, right in zip(histories["raw"], histories["aux"]):
        for key in ("order_sha256", "rng_sha256"):
            if left[key] != right[key]:
                raise ValueError(f"unmatched {key}")
    with (args.output / "frozen.json").open("x") as stream:
        json.dump(hashes, stream, indent=2)


def read(path):
    return json.loads(path.read_text())


def run(args):
    if args.command == "seal":
        return seal(args)
    training = args.command == "fit"
    if args.batch_size <= 0 or 64 % args.batch_size or args.epochs <= 0 or args.patience <= 0:
        raise ValueError("batch must divide 64 and budgets must be positive")
    if not math.isfinite(args.coefficient) or args.coefficient < 0:
        raise ValueError("invalid auxiliary weight")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.depth < 1 or args.hidden < 1 or not 0 <= args.dropout < 1:
        raise ValueError("invalid depth, hidden width or dropout")
    if not training:
        previous = read(args.output / args.arm / "config.json")
        for key in ("seed", "depth", "hidden", "dropout", "tag", "coefficient", "base_manifest", "base_labels", "horizon_frames"):
            if key in previous:
                setattr(args, key, previous[key])
    pl.seed_everything(args.seed, workers=True)
    model = make_model(args.arm, depth=args.depth, dropout=args.dropout, hidden=args.hidden)
    source = inventory(args.manifest, train_only=args.tiny)
    if bool(args.base_manifest) != bool(args.base_labels) or (args.base_manifest and args.tiny):
        raise ValueError("supply both base inputs for production extensions only")
    if args.base_manifest:
        check_extension(source, args.labels, args.base_manifest, args.base_labels)
    rows = monitor_rows(source, args.labels, subset=args.tiny)
    if not args.tiny:
        base_rows = [r for r in rows if not args.base_manifest or r["scene_id"] < 200]
        if any(len(split_rows(base_rows, k)) != n for k, n in COHORT.items()):
            raise ValueError("unexpected moderate cohort counts")
    if args.pooled_cache and args.arm != "pooled":
        raise ValueError("staged means apply only to pooled")
    pooled_path = Path(args.pooled_cache) if args.pooled_cache else None
    means = load_means(pooled_path, args.manifest) if pooled_path else None
    if args.local_extra and training:
        if not args.base_manifest:
            raise ValueError("local extension storage requires a checked base")
        for row in rows:
            if row["scene_id"] >= 200:
                path = Path(args.local_extra) / (row["sha256"] + ".npy")
                if args.allow_shared_extra and not path.exists():
                    if digest(row["path"]) != row["sha256"]:
                        raise ValueError("changed shared extension array")
                    continue
                if digest(path) != row["sha256"]:
                    raise ValueError(f"changed local stage {path}")
                release_pages(path)
                row.update(path=path, local_extra=True)
    shape = (args.tokens, 1024)
    config = dict(vars(args), manifest=str(args.manifest), labels=str(args.labels), output=str(args.output),
                  pooled_sha256=digest(pooled_path) if pooled_path else None,
                  shape=shape, effective_batch=64, horizon_frames=args.horizon_frames,
                  manifest_sha256=digest(args.manifest), labels_sha256=digest(args.labels),
                  parameters=sum(p.numel() for p in model.parameters()), shared_sha256=shared_digest(model),
                  lock_sha256=digest(Path(__file__).resolve().parents[2] / "training/uv.lock"),
                  augmentation="none", optimizer="AdamW", warmup_fraction=.05,
                  clip_norm=1., selection="first maximum observed validation pre-onset AP"
                  if not args.tiny else "first maximum tiny training AP",
                  git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  torch=str(torch.__version__), lightning=pl.__version__,
                  hardware=torch.cuda.get_device_name(0) if args.device == "gpu" else "cpu",
                  precision="bf16-mixed" if args.device == "gpu" else "32-true")
    if not training:
        fit = args.output / args.arm
        deployment = None
        if args.catalog:
            entry = read(Path(args.catalog))[str(fit.resolve())]
            frozen = {args.arm: entry["selection"]}
            deployment = entry["deployment_threshold"]
            config.update(catalog_sha256=digest(Path(args.catalog)), deployment_threshold=deployment)
        else:
            frozen = read(args.output / "frozen.json")
        selected = read(fit / "selection.json")
        previous = read(fit / "config.json")
        if (frozen[args.arm] != digest(fit / "selection.json") or selected["checkpoint"] != digest(fit / "best.pt")
                or selected["config"] != digest(fit / "config.json") or previous["tiny"]
                or any(previous[k] != config[k] for k in ("manifest_sha256", "labels_sha256", "precision",
                                                           "batch_size", "tokens"))):
            raise ValueError("changed selection or inputs")
        model.load_state_dict(torch.load(fit / "best.pt", map_location="cpu", weights_only=True))
        config.update(fit=previous, selection=selected)
        args.output = args.output / (args.arm + "-test")
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "config.json", config)
    loggers = [CSVLogger(str(args.output), name="history")]
    if args.wandb == "online":
        variant = "tiny" if args.tiny else f"h{args.horizon_frames}"
        if args.tag:
            variant += "-" + args.tag
        name = f"{args.command}-{args.arm}-moderate-{variant}-seed{args.seed}-{uuid4().hex[:8]}"
        logger = WandbLogger(entity="cv-final-project", project="libero-forecasting", name=name,
                            save_dir=str(args.output), config=config)
        save(args.output / "wandb.json", dict(url=logger.experiment.url, id=logger.experiment.id))
        loggers.append(logger)
    if training:
        train = split_rows(rows, "train")
        records = examples(train, args.horizon_frames)
        if args.tiny:
            records = tiny_records(records, {r["episode_id"] for r in train if r["onset"] is None})
        observed = [r for r in records if r["valid"]]
        dataset = Clips(train, observed, args.arm, shape, means)
        loader = make_loader(dataset, args, True)
        evaluations = {}
        for split in (["train"] if args.tiny else ["train", "val"]):
            subset = split_rows(rows, split)
            active = records if split == "train" else examples(subset, args.horizon_frames)
            data = dataset if args.tiny else Clips(subset, active, args.arm, shape, means)
            evaluations[split] = make_loader(data, args), onsets(subset, active)
        probe_ids = random.Random(SEED).sample(range(len(observed)), args.batch_size)
        save(args.output / "probe.json", [observed[i] for i in probe_ids])
        probe = torch.utils.data.default_collate([dataset[i] for i in probe_ids])
        exp = Experiment(args, model, evaluations, probe)
        trainer = pl.Trainer(accelerator=args.device, devices=1, precision=config["precision"],
                             max_epochs=args.epochs, accumulate_grad_batches=64 // args.batch_size,
                             gradient_clip_val=1., logger=loggers, enable_checkpointing=False,
                             enable_progress_bar=False, deterministic=True, inference_mode=False)
        trainer.fit(exp, loader)
        if not (args.output / "last.json").exists():
            raise RuntimeError("training ended before the declared stopping rule")
        best = read(args.output / "best.json")
        save(args.output / "selection.json", dict(epoch=exp.best_epoch, score=exp.best,
             threshold=best["train_threshold" if args.tiny else "val_threshold"],
             config=digest(args.output / "config.json"), checkpoint=digest(args.output / "best.pt"),
             predictions=digest(args.output / "predictions.csv")))
    else:
        from contextlib import nullcontext
        test = split_rows(rows, "test")
        records = examples(test, args.horizon_frames)
        loader = make_loader(Clips(test, records, args.arm, shape, means), args)
        device = torch.device("cuda" if args.device == "gpu" else "cpu")
        context = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if args.device == "gpu" else nullcontext
        metrics, predictions = evaluate(model.to(device), loader, device, context, onsets(test, records),
                                        selected["threshold"], deployment, args.horizon_frames)
        save(args.output / "metrics.json", metrics)
        write_csv(args.output / "predictions.csv", predictions)
        for logger in loggers:
            logger.log_metrics({"test_" + k: v for k, v in metrics.items()}, step=0)
    for logger in loggers:
        logger.finalize("success")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "seal", "test"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("raw", "aux", "pooled"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--catalog")
    parser.add_argument("--horizon-frames", type=int, choices=(16, 32, 64, 96), default=64)
    parser.add_argument("--allow-shared-extra", action="store_true")
    parser.add_argument("--local-extra")
    parser.add_argument("--base-manifest")
    parser.add_argument("--base-labels")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=4528)
    parser.add_argument("--dropout", type=float, default=.1)
    parser.add_argument("--weight-decay", type=float, default=.01)
    parser.add_argument("--tag")
    parser.add_argument("--pooled-cache")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="cpu")
    parser.add_argument("--wandb", choices=("disabled", "online"), default="disabled")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--coefficient", type=float, default=1.)
    args = parser.parse_args(argv)
    if args.command != "seal" and not (args.arm and args.manifest and args.labels):
        parser.error("fit and test require arm, manifest and labels")
    run(args)


if __name__ == "__main__":
    main()
