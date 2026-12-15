"""Fit a streaming Task 3 forecaster or evaluate a frozen validation selection."""

import argparse
import csv
import json
import math
import os
import subprocess
from pathlib import Path
from uuid import uuid4

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, WandbLogger
import torch
from torch.utils.data import DataLoader

from .models.streaming import StreamingForecaster
from .task3_data import OFFSETS, TIMEOUT_CUTOFFS, TIMEOUT_STEPS, clock_scores, collate, inventory, load_split
from .task3_metrics import Epoch, classification, cutoff_metrics, operating_points, select_threshold
from .task3_monitor import alert_threshold, forecast_metrics, monitor_metrics, monitor_rows
from .video.collection import digest


class Forecaster(pl.LightningModule):
    def __init__(self, model_options, pos_weight, weight, lr, target="completion", static=False, offsets=OFFSETS):
        super().__init__()
        self.save_hyperparameters()
        self.model = StreamingForecaster(**model_options)
        self.register_buffer("pos_weight", torch.tensor(float(pos_weight)))
        self.train_epoch = Epoch(self.hparams.offsets)
        self.val_epoch = Epoch(self.hparams.offsets)

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.hparams.lr)

    def step(self, batch, epoch):
        early_only = self.hparams.target == "timeout"
        observed = batch["x"][:, :TIMEOUT_STEPS] if early_only else batch["x"]
        if self.hparams.static:
            # One forward pass per episode, including a single dropout draw in training.
            logits, future, _ = self.model(observed[:, :1])
            logits = logits.expand(-1, observed.shape[1])
        else:
            logits, future, _ = self.model(observed)
        return epoch.step(batch, logits, future, self.pos_weight, self.hparams.weight, early_only=early_only)

    def log_epoch(self, prefix, epoch):
        metrics = epoch.metrics(self.hparams.weight)
        if self.hparams.target == "timeout":
            cutoffs, _, summary = cutoff_metrics(epoch.windows)
            metrics.update(summary)
            for frame, values in cutoffs.items():
                for key in ("ap", "auroc", "balanced_accuracy"):
                    metrics[f"frame_{frame}_{key}"] = values[key]
        self.log_dict({prefix + k: v for k, v in metrics.items()})

    def training_step(self, batch, batch_idx):
        return self.step(batch, self.train_epoch)

    def validation_step(self, batch, batch_idx):
        self.step(batch, self.val_epoch)

    def on_train_epoch_end(self):
        self.log_epoch("train_", self.train_epoch)
        self.train_epoch = Epoch(self.hparams.offsets)

    def on_validation_epoch_end(self):
        self.log_epoch("val_", self.val_epoch)
        self.val_epoch = Epoch(self.hparams.offsets)


def loader(sequences, config, shuffle=False):
    return DataLoader(sequences, batch_size=config["batch_size"], shuffle=shuffle, collate_fn=collate)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_curve(path, labels, scores):
    curve = operating_points(labels, scores)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(curve.keys())
        writer.writerows(zip(*curve.values(), strict=True))


@torch.inference_mode()
def evaluate(checkpoint, train, sequences, config, output, thresholds=None, onsets=None):
    model = Forecaster.load_from_checkpoint(checkpoint, map_location="cpu", weights_only=True).eval()
    epoch = Epoch(model.hparams.offsets)
    for batch in loader(sequences, config):
        model.step(batch, epoch)
    labels, scores = epoch.labels_scores()
    clock = clock_scores(train, sequences)
    selecting = thresholds is None
    if onsets is not None:
        clock = clock.astype(float)
    if selecting:
        if onsets is None:
            thresholds = dict(model=select_threshold(labels, scores), clock=select_threshold(labels, clock))
        else:
            thresholds = dict(model=alert_threshold(epoch.windows, scores, onsets),
                              clock=alert_threshold(epoch.windows, clock, onsets))
    metrics = epoch.metrics(model.hparams.weight, thresholds["model"])
    metrics.update({"clock_" + k: v for k, v in classification(labels, clock, thresholds["clock"]).items()})
    if onsets is not None:
        events, matched = {}, {}
        for source, values in (("model", scores), ("clock", clock)):
            args = (epoch.windows, values, onsets, thresholds[source])
            horizon = config.get("horizon_frames")
            result = monitor_metrics(*args) if horizon is None else forecast_metrics(*args, horizon)
            summary, events[source], matched[source] = result
            prefix = "" if source == "model" else "clock_"
            metrics.update({prefix + k: v for k, v in summary.items()})
        write_json(output / "alerts.json", events)
        write_json(output / "matched_times.json", matched)
    if config.get("target") == "timeout":
        cutoffs, selected, summary = cutoff_metrics(
            epoch.windows, clock, None if selecting else thresholds["cutoffs"])
        thresholds["cutoffs"] = selected
        metrics.update(summary)
        for frame, row in cutoffs.items():
            metrics.update({f"frame_{frame}_{k}": v for k, v in row.items()})
        write_json(output / "cutoffs.json", cutoffs)
    write_predictions(output / "predictions.csv", epoch.windows, clock)
    if config.get("horizon_frames") is not None:
        # Frozen sensitivity replay. Only eligibility changes, including for the clock.
        active = [dict(s, valid=s["active"]) for s in sequences]
        expanded = Epoch(model.hparams.offsets)
        for batch in loader(active, config):
            model.step(batch, expanded)
        write_predictions(output / "active_predictions.csv", expanded.windows, clock_scores(train, active).astype(float))
    write_curve(output / "precision_recall.csv", labels, scores)
    write_curve(output / "clock_precision_recall.csv", labels, clock)
    write_json(output / "metrics.json", metrics)
    return metrics, thresholds


def write_predictions(path, windows, clock):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["episode_id", "cutoff_frame", "label", "score", "clock_score"])
        for row, baseline in zip(windows, clock, strict=True):
            writer.writerow((*row, baseline))


def loggers(args, config):
    result = [CSVLogger(str(args.output), name="history")]
    if args.wandb != "disabled":
        variant = "residual" if config["weight"] else "classification"
        if config.get("target") == "timeout":
            variant = "timeout-" + variant
        elif config.get("target") == "monitor":
            variant = "monitor-" + variant
            if config.get("horizon_frames") is not None:
                variant = f"h{config['horizon_frames']}-" + variant
            if config.get("static"):
                variant = "reset-" + variant
            if config.get("moderate"):
                variant = "moderate-" + variant
        name = (f"{args.command}-{config['backbone']}-task3-{config['encoder']}-{variant}"
                f"-seed{config['seed']}-{uuid4().hex[:8]}")
        result.append(WandbLogger(entity="cv-final-project", project="libero-forecasting",
                                  name=name, save_dir=str(args.output), config=config,
                                  offline=args.wandb == "offline"))
    return result


def finalize(logs, prefix, metrics):
    for logger in logs:
        logger.log_metrics({prefix + k: v for k, v in metrics.items()})
        logger.finalize("success")
        if isinstance(logger, WandbLogger):
            logger.experiment.finish()


def fit(args, rows, identity):
    if not math.isfinite(args.weight) or args.weight < 0:
        raise ValueError("weight must be finite and nonnegative")
    if args.encoder == "dinov2" and (args.backbone != "mlp" or args.weight):
        raise ValueError("DINOv2 control uses a classification-only MLP")
    if any(row.get("encoder", args.encoder) != args.encoder for row in rows):
        raise ValueError("encoder mismatch")
    if args.device == "gpu":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    pl.seed_everything(args.seed, workers=True)
    train, train_hash = load_split(rows, "train", args.target)
    val, val_hash = load_split(rows, "val", args.target)
    timeout = args.target == "timeout"
    monitor = "val_mean_ap" if timeout else "val_ap"
    if timeout and any(int(s["valid"].sum()) != TIMEOUT_STEPS for s in train + val):
        raise ValueError("timeout protocol requires all twelve early cutoffs per rollout")
    labels = torch.cat([s["y"][s["valid"]] for s in train])
    positives = int(labels.sum())
    if not 0 < positives < len(labels):
        raise ValueError("training needs both classes")
    monitoring = args.target == "monitor"
    pos_weight = 1.0 if monitoring else (len(labels) - positives) / positives
    h = args.horizon_frames
    if h == 0 and args.weight:
        raise ValueError("zero-horizon residual is redundant")
    offsets = OFFSETS if h is None else ((h // 16,) if h else ())
    options = dict(backbone=args.backbone, hidden_dim=args.width, depth=args.depth,
                   dropout=args.dropout, memory_tokens=args.memory_tokens, num_heads=args.heads,
                   num_future_offsets=len(offsets) if args.weight else 0)
    static = rows[0].get("frame_source") == "reset"
    if any((r.get("frame_source") == "reset") != static for r in rows):
        raise ValueError("mixed reset and streaming inputs")
    if static and (args.encoder != "dinov2" or not monitoring):
        raise ValueError("reset requires DINO monitor")
    identity.update(static=static, moderate=rows[0]["episode_id"].startswith("task3-moderate/"))
    model = Forecaster(options, pos_weight, args.weight, args.lr, args.target, static, offsets)
    config = dict(vars(args), manifest=str(args.manifest), output=str(args.output), **identity,
                  train_hash=train_hash, val_hash=val_hash, pos_weight=pos_weight, model=options,
                  parameters=sum(p.numel() for p in model.parameters()), future_offsets=offsets,
                  clip_frames=16, stride=16, horizon_seconds=3 if args.target == "completion" else (None if h is None else h / 20),
                  supervision_end_frame=TIMEOUT_CUTOFFS[-1] if timeout else None,
                  evaluation_frames=TIMEOUT_CUTOFFS if timeout else None,
                  train_positives=positives, train_negatives=len(labels) - positives,
                  selection="maximum " + monitor)
    write_json(args.output / "config.json", config)
    logs = loggers(args, config)
    checkpoint = ModelCheckpoint(dirpath=args.output / "checkpoints", filename="best", monitor=monitor,
                                 mode="max", save_top_k=1, save_on_train_epoch_end=False)
    stop = EarlyStopping(monitor=monitor, mode="max", patience=args.patience,
                         check_on_train_epoch_end=False)
    trainer = pl.Trainer(accelerator=args.device, devices=1, max_epochs=args.epochs,
                         callbacks=[checkpoint, stop], logger=logs, deterministic=True,
                         num_sanity_val_steps=0, enable_progress_bar=False, log_every_n_steps=1)
    trainer.fit(model, loader(train, config, True), loader(val, config))
    best = Path(checkpoint.best_model_path)
    onsets = {r["episode_id"]: r["onset"] for r in rows if r["split"] == "val"} if monitoring else None
    metrics, thresholds = evaluate(best, train, val, config, args.output, onsets=onsets)
    write_json(args.output / "selection.json", dict(config=config, checkpoint=str(best.relative_to(args.output.resolve())),
               checkpoint_hash=digest(best), thresholds=thresholds))
    finalize(logs, "selected_val_", metrics)


def held_out(args, rows, identity):
    selected = json.loads((args.fit / "selection.json").read_text())
    config = selected["config"]
    if config.get("horizon_frames") != args.horizon_frames:
        raise ValueError("changed forecast horizon")
    checkpoint = args.fit / selected["checkpoint"]
    if digest(checkpoint) != selected["checkpoint_hash"] or identity["manifest_hash"] != config["manifest_hash"]:
        raise ValueError("checkpoint or manifest changed since validation")
    target = config.get("target", "completion")
    if config.get("labels_sha256") != identity.get("labels_sha256") or config.get("monitor_smoke"):
        raise ValueError("changed monitor labels or attempted held-out evaluation on smoke data")
    train, train_hash = load_split(rows, "train", target)
    if train_hash != config["train_hash"]:
        raise ValueError("clock baseline training cache changed")
    test, test_hash = load_split(rows, "test", target)
    if target == "timeout" and any(int(s["valid"].sum()) != TIMEOUT_STEPS for s in test):
        raise ValueError("incomplete early test trajectory")
    provenance = dict(config, evaluation=identity, test_hash=test_hash,
                      checkpoint_hash=selected["checkpoint_hash"], thresholds=selected["thresholds"])
    write_json(args.output / "config.json", provenance)
    logs = loggers(args, provenance)
    onsets = {r["episode_id"]: r["onset"] for r in rows if r["split"] == "test"} if target == "monitor" else None
    metrics, _ = evaluate(checkpoint, train, test, config, args.output, selected["thresholds"], onsets)
    finalize(logs, "test_", metrics)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit")
    test = commands.add_parser("test")
    for command in (train, test):
        command.add_argument("--horizon-frames", type=int)
        command.add_argument("--labels", help="Frozen Gemini onset JSONL for monitor mode")
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--wandb", choices=["online", "offline", "disabled"], default="online")
    test.add_argument("--fit", type=Path, required=True)
    train.add_argument("--monitor-smoke", action="store_true")
    train.add_argument("--target", choices=["completion", "timeout", "monitor"], default="completion")
    train.add_argument("--encoder", choices=["vjepa2", "dinov2"], required=True)
    train.add_argument("--backbone", choices=["mlp", "rnn", "gru", "transformer"], required=True)
    train.add_argument("--weight", type=float, default=0, help="Residual loss coefficient. Zero disables it.")
    train.add_argument("--width", type=int, default=256)
    train.add_argument("--depth", type=int, default=1)
    train.add_argument("--heads", type=int, default=4)
    train.add_argument("--memory-tokens", type=int, default=4)
    train.add_argument("--dropout", type=float, default=0.1)
    train.add_argument("--lr", type=float, default=0.001)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--epochs", type=int, default=100)
    train.add_argument("--patience", type=int, default=12)
    train.add_argument("--seed", type=int, default=2026)
    train.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    args = parser.parse_args(argv)
    h = args.horizon_frames
    if h is not None and (not args.labels or h < 0 or h % 16):
        parser.error("forecasting requires labels and nonnegative whole-clip horizons")
    rows = [dict(r, horizon_frames=h) for r in inventory(args.manifest)]
    root = Path(__file__).resolve().parents[2]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    hardware = torch.cuda.get_device_name(0) if getattr(args, "device", "cpu") == "gpu" else "cpu"
    identity = dict(git_commit=commit, hardware=hardware, manifest_hash=digest(args.manifest),
                    training_lock=digest(root / "training/uv.lock"), torch=str(torch.__version__),
                    lightning=pl.__version__)
    if args.command == "fit" and (bool(args.labels) != (args.target == "monitor")
                                  or (args.monitor_smoke and not args.labels)):
        parser.error("monitor mode requires --labels and other modes must omit it")
    if args.labels:
        identity["labels_sha256"] = digest(Path(args.labels))
        rows = monitor_rows(rows, Path(args.labels), smoke=getattr(args, "monitor_smoke", False))
        identity["classification_weighting"] = "equal classes, equal episodes within class, equal eligible clips within episode-class"
    args.output.mkdir(parents=True, exist_ok=False)
    if args.command == "fit":
        fit(args, rows, identity)
    else:
        held_out(args, rows, identity)


if __name__ == "__main__":
    main()
