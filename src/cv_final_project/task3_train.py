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
from .task3_data import OFFSETS, clock_scores, collate, inventory, load_split
from .task3_metrics import Epoch, classification, operating_points, select_threshold
from .video.collection import digest


class Forecaster(pl.LightningModule):
    def __init__(self, model_options, pos_weight, weight, lr):
        super().__init__()
        self.save_hyperparameters()
        self.model = StreamingForecaster(**model_options)
        self.register_buffer("pos_weight", torch.tensor(float(pos_weight)))
        self.train_epoch = Epoch()
        self.val_epoch = Epoch()

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.hparams.lr)

    def step(self, batch, epoch):
        logits, future, _ = self.model(batch["x"])
        return epoch.step(batch, logits, future, self.pos_weight, self.hparams.weight)

    def training_step(self, batch, batch_idx):
        return self.step(batch, self.train_epoch)

    def validation_step(self, batch, batch_idx):
        self.step(batch, self.val_epoch)

    def on_train_epoch_end(self):
        self.log_dict({"train_" + k: v for k, v in self.train_epoch.metrics(self.hparams.weight).items()})
        self.train_epoch = Epoch()

    def on_validation_epoch_end(self):
        self.log_dict({"val_" + k: v for k, v in self.val_epoch.metrics(self.hparams.weight).items()})
        self.val_epoch = Epoch()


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
def evaluate(checkpoint, train, sequences, config, output, thresholds=None):
    model = Forecaster.load_from_checkpoint(checkpoint, map_location="cpu", weights_only=True).eval()
    epoch = Epoch()
    for batch in loader(sequences, config):
        model.step(batch, epoch)
    labels, scores = epoch.labels_scores()
    clock = clock_scores(train, sequences)
    if thresholds is None:
        thresholds = dict(model=select_threshold(labels, scores), clock=select_threshold(labels, clock))
    metrics = epoch.metrics(model.hparams.weight, thresholds["model"])
    metrics.update({"clock_" + k: v for k, v in classification(labels, clock, thresholds["clock"]).items()})
    with (output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["episode_id", "cutoff_frame", "label", "score", "clock_score"])
        for row, baseline in zip(epoch.windows, clock, strict=True):
            writer.writerow((*row, baseline))
    write_curve(output / "precision_recall.csv", labels, scores)
    write_curve(output / "clock_precision_recall.csv", labels, clock)
    write_json(output / "metrics.json", metrics)
    return metrics, thresholds


def loggers(args, config):
    result = [CSVLogger(str(args.output), name="history")]
    if args.wandb != "disabled":
        variant = "residual" if config["weight"] else "classification"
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
    train, train_hash = load_split(rows, "train")
    val, val_hash = load_split(rows, "val")
    labels = torch.cat([s["y"][s["valid"]] for s in train])
    positives = int(labels.sum())
    if not 0 < positives < len(labels):
        raise ValueError("training needs both classes")
    pos_weight = (len(labels) - positives) / positives
    options = dict(backbone=args.backbone, hidden_dim=args.width, depth=args.depth,
                   dropout=args.dropout, memory_tokens=args.memory_tokens, num_heads=args.heads,
                   num_future_offsets=len(OFFSETS) if args.weight else 0)
    model = Forecaster(options, pos_weight, args.weight, args.lr)
    config = dict(vars(args), manifest=str(args.manifest), output=str(args.output), **identity,
                  train_hash=train_hash, val_hash=val_hash, pos_weight=pos_weight, model=options,
                  parameters=sum(p.numel() for p in model.parameters()), future_offsets=OFFSETS,
                  clip_frames=16, stride=16, horizon_seconds=3, selection="maximum validation AP")
    write_json(args.output / "config.json", config)
    logs = loggers(args, config)
    checkpoint = ModelCheckpoint(dirpath=args.output / "checkpoints", filename="best", monitor="val_ap",
                                 mode="max", save_top_k=1, save_on_train_epoch_end=False)
    stop = EarlyStopping(monitor="val_ap", mode="max", patience=args.patience,
                         check_on_train_epoch_end=False)
    trainer = pl.Trainer(accelerator=args.device, devices=1, max_epochs=args.epochs,
                         callbacks=[checkpoint, stop], logger=logs, deterministic=True,
                         num_sanity_val_steps=0, enable_progress_bar=False, log_every_n_steps=1)
    trainer.fit(model, loader(train, config, True), loader(val, config))
    best = Path(checkpoint.best_model_path)
    metrics, thresholds = evaluate(best, train, val, config, args.output)
    write_json(args.output / "selection.json", dict(config=config, checkpoint=str(best.relative_to(args.output.resolve())),
               checkpoint_hash=digest(best), thresholds=thresholds))
    finalize(logs, "selected_val_", metrics)


def held_out(args, rows, identity):
    selected = json.loads((args.fit / "selection.json").read_text())
    config = selected["config"]
    checkpoint = args.fit / selected["checkpoint"]
    if digest(checkpoint) != selected["checkpoint_hash"] or identity["manifest_hash"] != config["manifest_hash"]:
        raise ValueError("checkpoint or manifest changed since validation")
    train, train_hash = load_split(rows, "train")
    if train_hash != config["train_hash"]:
        raise ValueError("clock baseline training cache changed")
    test, test_hash = load_split(rows, "test")
    provenance = dict(config, evaluation=identity, test_hash=test_hash,
                      checkpoint_hash=selected["checkpoint_hash"], thresholds=selected["thresholds"])
    write_json(args.output / "config.json", provenance)
    logs = loggers(args, provenance)
    metrics, _ = evaluate(checkpoint, train, test, config, args.output, selected["thresholds"])
    finalize(logs, "test_", metrics)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit")
    test = commands.add_parser("test")
    for command in (train, test):
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--wandb", choices=["online", "offline", "disabled"], default="online")
    test.add_argument("--fit", type=Path, required=True)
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
    rows = inventory(args.manifest)
    root = Path(__file__).resolve().parents[2]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    hardware = torch.cuda.get_device_name(0) if getattr(args, "device", "cpu") == "gpu" else "cpu"
    identity = dict(git_commit=commit, hardware=hardware, manifest_hash=digest(args.manifest),
                    training_lock=digest(root / "training/uv.lock"), torch=str(torch.__version__),
                    lightning=pl.__version__)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.command == "fit":
        fit(args, rows, identity)
    else:
        held_out(args, rows, identity)


if __name__ == "__main__":
    main()
