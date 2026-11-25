"""Train on cached synthetic embeddings and evaluate a fixed validation selection."""

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from statistics import mean
from time import perf_counter
from uuid import uuid4

import lightning as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, WandbLogger
import torch
from torch import nn
from torch.utils.data import DataLoader

from .synthetic_embedding_data import SyntheticEmbeddingDataset, _load_manifest
from .synthetic_single_fit import (
    _ARCHITECTURES,
    _AUXILIARY,
    _manifest_sha,
    _model_settings,
    _new_model,
)
from .synthetic_video import _environment


METRIC = "mean_xy_error_px"
MONITOR = f"validation/{METRIC}"
_SPLITS = ("train", "validation", "test")
_EPOCH_METRICS = ("loss", "xy_mse", METRIC)
_TRACKING_MODES = ("disabled", "offline", "online")
_OVERFIT_RULE = {
    "minimum_confirmation_epoch": 40,
    "block_epochs": 5,
    "validation_increase_fraction": 0.10,
    "training_decrease_fraction": 0.02,
    "consecutive_blocks": 3,
    "metric": METRIC,
}


def _future_error_sum(predicted, target, mask):
    """Sum feature-mean squared errors over valid offset targets."""
    if (predicted.shape != target.shape or target.ndim != 3 or target.shape[-1] == 0
            or mask.dtype != torch.bool or mask.shape != target.shape[:2]):
        raise ValueError("future embeddings and boolean mask must have shapes [B,K,D] and [B,K]")
    error_sum = nn.functional.mse_loss(predicted[mask], target[mask], reduction="sum")
    return error_sum / target.shape[-1], mask.sum()


@dataclass(frozen=True)
class TrainingConfig:
    model: str
    seed: int
    epochs: int
    learning_rate: float
    batch_size: int
    aux_weight: float
    num_workers: int = 0
    width: int | None = None
    depth: int | None = None
    stop_on_overfit: bool = False

    def __post_init__(self):
        if self.model not in _ARCHITECTURES:
            raise ValueError(f"unknown model: {self.model}")
        for name, minimum, maximum in (
            ("seed", 0, 2**32 - 1), ("epochs", 1, None),
            ("batch_size", 1, None), ("num_workers", 0, None),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
                raise ValueError(f"invalid {name}: {value!r}")
        for name in ("learning_rate", "aux_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("width", "depth"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"invalid {name}: {value!r}")
        if self.model == "causal_transformer" and self.width is not None and self.width % 4:
            raise ValueError("transformer width must be divisible by 4 attention heads")
        if type(self.stop_on_overfit) is not bool:
            raise ValueError("stop_on_overfit must be a boolean")


def _configured_model_settings(config, input_dim, num_future_offsets):
    settings = _model_settings(config.model, input_dim, num_future_offsets)
    backbone = settings["baseline"] if config.model == _AUXILIARY else settings
    if config.width is not None:
        backbone["hidden_dim"] = config.width
        if config.model == "causal_transformer":
            backbone["feedforward_dim"] = 2 * config.width
    if config.depth is not None:
        backbone["num_layers"] = config.depth
    return settings


class _StopOnOverfit(pl.Callback):
    """Set Lightning's stop flag after sustained train/validation divergence."""

    def __init__(self):
        self._validation = None
        self._epochs = []
        self._best_block = None
        self._consecutive = 0
        self.completed_epochs = 0
        self.decision = None

    def on_validation_end(self, trainer, pl_module):
        if not trainer.sanity_checking:
            self._validation = (trainer.current_epoch + 1, float(trainer.callback_metrics[MONITOR]))

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch + 1
        if self._validation is None or self._validation[0] != epoch:
            raise RuntimeError("overfit detection requires validation from the same training epoch")
        self.completed_epochs = epoch
        train = float(trainer.callback_metrics[f"train/{METRIC}"])
        self._epochs.append((train, self._validation[1]))
        self._validation = None
        if len(self._epochs) != _OVERFIT_RULE["block_epochs"]:
            return
        train_errors, validation_errors = zip(*self._epochs, strict=True)
        block = {
            "first_epoch": epoch - len(self._epochs) + 1,
            "last_epoch": epoch,
            "training_mean_xy_error_px": mean(train_errors),
            "validation_mean_xy_error_px": mean(validation_errors),
        }
        self._epochs.clear()
        reference = self._best_block
        if reference is None or block["validation_mean_xy_error_px"] < reference["validation_mean_xy_error_px"]:
            self._best_block = block
            self._consecutive = 0
            return
        validation, best_val = block["validation_mean_xy_error_px"], reference["validation_mean_xy_error_px"]
        training, best_train = block["training_mean_xy_error_px"], reference["training_mean_xy_error_px"]
        confirms = (
            epoch >= _OVERFIT_RULE["minimum_confirmation_epoch"]
            and validation > best_val and validation >= best_val * (1 + _OVERFIT_RULE["validation_increase_fraction"])
            and training < best_train and training <= best_train * (1 - _OVERFIT_RULE["training_decrease_fraction"])
        )
        self._consecutive = self._consecutive + 1 if confirms else 0
        if self._consecutive >= _OVERFIT_RULE["consecutive_blocks"]:
            self.decision = {"reference_block": reference, "latest_block": block,
                             "consecutive_confirming_blocks": self._consecutive}
            trainer.should_stop = True


class SyntheticForecastModule(pl.LightningModule):
    """Keep model weights in the forecasting module and aggregate per-example metrics."""

    def __init__(self, model: nn.Module, *, use_future: bool, learning_rate: float, aux_weight: float):
        super().__init__()
        self.model = model
        self.use_future = use_future
        self.learning_rate = learning_rate
        self.aux_weight = aux_weight
        self.predictions: list[dict] = []
        self._future_totals = {}

    def configure_optimizers(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)

    def _step(self, batch, stage):
        observed = batch["observed_embeddings"]
        target = batch["target_xy"]
        output = self.model(observed)
        if self.use_future:
            xy, future = output
            auxiliary_sum, valid_count = _future_error_sum(
                future, batch["future_embeddings"], batch["future_mask"],
            )
            auxiliary = auxiliary_sum / valid_count.clamp_min(1)
        else:
            xy = output
        if xy.shape != target.shape:
            raise ValueError("XY model output must match target shape [B,2]")

        meta = batch["metadata"]
        scale = torch.stack((meta["width"] - 1, meta["height"] - 1), dim=1).to(xy)
        squared_error = nn.functional.mse_loss(xy, target)
        pixel_errors = torch.linalg.vector_norm((xy - target) * scale, dim=1)
        loss = squared_error + self.aux_weight * auxiliary if self.use_future else squared_error
        metrics = {
            "loss": loss,
            "xy_mse": squared_error,
            METRIC: pixel_errors.mean(),
        }
        if self.use_future:
            metrics["aux_mse"] = auxiliary
        if not torch.isfinite(torch.stack(tuple(metrics.values()))).all():
            raise FloatingPointError(f"{stage} encountered nonfinite loss or error")
        for name in _EPOCH_METRICS:
            self.log(f"{stage}/{name}", metrics[name], on_step=False, on_epoch=True, batch_size=xy.shape[0])
        self.log(f"{stage}/sample_count", xy.new_tensor(xy.shape[0]), on_step=False,
                 on_epoch=True, reduce_fx="sum")
        if self.use_future:
            # The optimizer uses each batch's valid-target mean. For reporting,
            # pool valid target errors across the whole epoch before dividing.
            prior_sum, prior_count = self._future_totals.get(stage, (0, 0))
            self._future_totals[stage] = (prior_sum + auxiliary_sum.detach(), prior_count + valid_count)
        if stage == "test":
            self._record_predictions(meta, target, xy, scale, pixel_errors)
        return loss

    def _record_predictions(self, metadata, target, prediction, scale, errors):
        for index, sample_id in enumerate(metadata["sample_id"]):
            self.predictions.append({
                "sample_id": sample_id,
                "trajectory_id": metadata["trajectory_id"][index],
                "split": metadata["split"][index],
                "width": int(metadata["width"][index]),
                "height": int(metadata["height"][index]),
                "cutoff_frame": int(metadata["cutoff_frame"][index]),
                "target_frame": int(metadata["target_frame"][index]),
                "target_xy_normalized": target[index].tolist(),
                "prediction_xy_normalized": prediction[index].tolist(),
                "target_xy_px": (target[index] * scale[index]).tolist(),
                "prediction_xy_px": (prediction[index] * scale[index]).tolist(),
                "xy_error_px": errors[index].item(),
            })

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "validation")

    def test_step(self, batch, batch_idx):
        return self._step(batch, "test")

    def _log_future_epoch(self, stage):
        if stage in self._future_totals:
            total, count = self._future_totals.pop(stage)
            # Zero with count zero means no auxiliary supervision in this epoch.
            self.log(f"{stage}/aux_mse", total / count.clamp_min(1), on_step=False, on_epoch=True)
            self.log(f"{stage}/aux_valid_count", count.to(total), on_step=False, on_epoch=True)

    def on_train_epoch_end(self):
        self._log_future_epoch("train")

    def on_validation_epoch_end(self):
        self._log_future_epoch("validation")

    def on_test_epoch_end(self):
        self._log_future_epoch("test")


def _inputs(source_path, cache_path):
    source = Path(source_path).resolve()
    cache = Path(cache_path).resolve()
    source_sha, source_manifest = _load_manifest(source)
    cache_sha, cache_manifest = _load_manifest(cache)
    ids = {split: [] for split in _SPLITS}
    for row in source_manifest.get("records", []):
        if row["split"] not in ids:
            raise ValueError(f"S5 requires train/validation/test splits, got {row['split']!r}")
        ids[row["split"]].append(row["sample_id"])
    if any(not values for values in ids.values()):
        raise ValueError("S5 requires nonempty train, validation and test splits")
    provenance = {
        "source_manifest_sha256": source_sha,
        "cache_manifest_sha256": cache_sha,
        "split_sample_ids": ids,
        "split_counts": {name: len(values) for name, values in ids.items()},
        "cache_model_id": cache_manifest.get("model_id"),
        "cache_model_revision": cache_manifest.get("model_revision"),
    }
    return source, cache, provenance


def _loader(source, cache, split, config):
    data = SyntheticEmbeddingDataset(source, cache, split=split, require_future=config.model == _AUXILIARY)
    return DataLoader(
        data,
        batch_size=config.batch_size,
        shuffle=split == "train",
        generator=torch.Generator(device="cpu").manual_seed(config.seed),
        num_workers=config.num_workers,
        drop_last=False,
    )


def _trainer_settings(device, output, loggers):
    if device == "cpu":
        accelerator, devices = "cpu", 1
    elif re.fullmatch(r"cuda(?::\d+)?", device):
        accelerator = "gpu"
        devices = [int(device.split(":")[1])] if ":" in device else [0]
        if not torch.cuda.is_available() or devices[0] >= torch.cuda.device_count():
            raise ValueError(f"CUDA device unavailable: {device}")
    else:
        raise ValueError("device must be cpu, cuda or cuda:<device-index>")
    return {
        "accelerator": accelerator, "devices": devices, "precision": "32-true",
        "deterministic": True, "logger": loggers, "default_root_dir": output,
        "enable_model_summary": False, "enable_progress_bar": False,
        "log_every_n_steps": 1, "num_sanity_val_steps": 0,
    }


def _tracking(stage, output, config, report, mode, project, variant):
    if mode not in _TRACKING_MODES:
        raise ValueError(f"invalid tracking mode: {mode}")
    csv_logger = CSVLogger(str(output), name="metrics", version="")
    if mode == "disabled":
        return [csv_logger], None
    import wandb

    if wandb.run is not None:
        raise RuntimeError("an existing W&B run is active in this process")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if not variant:
        variant = f"aux-mse{config.aux_weight:g}" if config.model == _AUXILIARY else "baseline"
        if config.width is not None or config.depth is not None:
            settings = report["model_settings"]
            backbone = settings["baseline"] if config.model == _AUXILIARY else settings
            variant = f"{variant}-w{backbone['hidden_dim']}-d{backbone['num_layers']}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", variant):
        raise ValueError("variant must be a short run-name component")
    model_label = config.model.replace("_", "-")
    run_name = (
        f"{stage}-{model_label}-synthetic-acceleration-{variant}"
        f"-seed{config.seed}-{timestamp}-{uuid4().hex[:6]}"
    )
    logger = WandbLogger(
        project=project, entity="cv-final-project", name=run_name, save_dir=str(output),
        offline=mode == "offline", log_model=False, mode=mode, save_code=False,
    )
    run = logger.experiment
    try:
        logger.log_hyperparams({
            key: value for key, value in report.items() if key not in {"split_sample_ids", "status"}
        })
    except Exception:
        run.finish(exit_code=1)
        raise
    return [csv_logger, logger], run


def _run_identity(run):
    if run is None:
        return None
    return {"id": run.id, "name": run.name, "url": run.url}


def _write_json(path, payload):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def _report(stage, config, inputs, device, mode):
    env = _environment()
    env.update(
        torch=str(torch.__version__), torch_threads=torch.get_num_threads(),
        lightning=str(pl.__version__), device=device,
    )
    if device.startswith("cuda") and torch.cuda.is_available():
        index = int(device.split(":")[1]) if ":" in device else 0
        if index < torch.cuda.device_count():
            env["cuda_device_name"] = torch.cuda.get_device_name(index)
            env["cuda_runtime"] = torch.version.cuda
    configuration = asdict(config)
    if not config.stop_on_overfit:
        del configuration["stop_on_overfit"]
    return {
        "schema_version": 1,
        "stage": stage,
        "status": "failed",
        "config": {key: value for key, value in configuration.items() if value is not None},
        "environment": env,
        "tracking_mode": mode,
        "metric": METRIC,
        "objective": "normalized XY MSE with weighted masked future MSE for the auxiliary GRU",
        **inputs,
    }


def fit(
    source_manifest, cache_manifest, output, *, config, device,
    tracking="disabled", wandb_project="synthetic-forecasting", variant=None,
):
    """Fit one fresh model and select its checkpoint by validation pixel error."""
    source, cache, inputs = _inputs(source_manifest, cache_manifest)
    trainer_args = _trainer_settings(device, Path(output), False)
    output = Path(output).resolve()
    report = _report("fit", config, inputs, device, tracking)
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    run = None
    try:
        pl.seed_everything(config.seed, workers=True)
        train = _loader(source, cache, "train", config)
        val = _loader(source, cache, "validation", config)
        example = train.dataset[0]
        offsets = example["future_embeddings"].shape[0] if config.model == _AUXILIARY else 0
        settings = _configured_model_settings(config, example["observed_embeddings"].shape[-1], offsets)
        report["model_settings"] = settings
        report["selection"] = {"monitor": MONITOR, "mode": "min"}
        report["optimizer"] = "Adam"
        report["max_steps"] = len(train) * config.epochs
        report["validation_every_epochs"] = 1
        report["baselines"] = ["last-position persistence", "centroid quadratic fit"]
        stopper = _StopOnOverfit() if config.stop_on_overfit else None
        if stopper is not None:
            report["overfit_stopping_rule"] = _OVERFIT_RULE.copy()
        model = SyntheticForecastModule(
            _new_model(config.model, settings), use_future=config.model == _AUXILIARY,
            learning_rate=config.learning_rate, aux_weight=config.aux_weight,
        )
        report["parameter_count"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        _write_json(output / "plan.json", {**report, "status": "planned"})
        checkpoint = ModelCheckpoint(
            dirpath=output / "checkpoints", filename="best", auto_insert_metric_name=False,
            save_top_k=1, save_weights_only=True, monitor=MONITOR, mode="min",
            save_on_train_epoch_end=False, enable_version_counter=False,
        )
        loggers, run = _tracking("train", output, config, report, tracking, wandb_project, variant)
        report["wandb"] = _run_identity(run)
        trainer_args.update(logger=loggers, default_root_dir=output)
        callbacks = [checkpoint]
        if stopper is not None:
            callbacks.append(stopper)
        trainer = pl.Trainer(
            **trainer_args, callbacks=callbacks, max_epochs=config.epochs, check_val_every_n_epoch=1,
        )
        trainer.fit(model, train_dataloaders=train, val_dataloaders=val)
        if not checkpoint.best_model_path or checkpoint.best_model_score is None:
            raise RuntimeError("validation did not select a checkpoint")
        best = Path(checkpoint.best_model_path)
        best_score = checkpoint.best_model_score.item()
        if not math.isfinite(best_score):
            raise RuntimeError("validation selected a nonfinite score")
        report.update(
            status="passed",
            selected_checkpoint=best.relative_to(output).as_posix(),
            selected_checkpoint_sha256=_manifest_sha(best),
            validation_mean_xy_error_px=best_score,
            optimizer_steps=trainer.global_step,
            metrics_csv="metrics/metrics.csv",
        )
        if stopper is not None:
            report["stopping"] = {
                "reason": "overfit" if stopper.decision else "epoch_budget",
                "epoch": stopper.completed_epochs,
                "stopped_early": stopper.completed_epochs < config.epochs,
                **(stopper.decision or {}),
            }
            if run is not None:
                run.summary["stopping"] = report["stopping"]
    except (OSError, ValueError, RuntimeError, FloatingPointError) as exc:
        report["failure"] = str(exc)
    finally:
        report["elapsed_seconds"] = perf_counter() - start
        _write_json(output / "report.json", report)
        if run is not None:
            run.finish(exit_code=int(report["status"] != "passed"))
    return report


def _read_selection(fit_report, inputs):
    path = Path(fit_report).resolve()
    _, selected = _load_manifest(path)
    if (
        selected.get("stage") != "fit" or selected.get("status") != "passed"
        or selected.get("selection") != {"monitor": MONITOR, "mode": "min"}
    ):
        raise ValueError("fit report must have a passing validation-selected checkpoint")
    for key in ("source_manifest_sha256", "cache_manifest_sha256"):
        if selected.get(key) != inputs[key]:
            raise ValueError(f"{key} differs from the fit report")
    relative = Path(selected["selected_checkpoint"])
    checkpoint = (path.parent / relative).resolve()
    if relative.is_absolute() or not checkpoint.is_relative_to(path.parent):
        raise ValueError("selected checkpoint must stay inside the fit directory")
    if _manifest_sha(checkpoint) != selected.get("selected_checkpoint_sha256"):
        raise ValueError("selected checkpoint hash differs from the fit report")
    return selected, checkpoint, _manifest_sha(path)


def evaluate(
    source_manifest, cache_manifest, output, *, fit_report, device,
    tracking="disabled", wandb_project="synthetic-forecasting", variant=None,
):
    """Score the exact validation-selected checkpoint on the test split once."""
    source, cache, inputs = _inputs(source_manifest, cache_manifest)
    selected, checkpoint, fit_sha = _read_selection(fit_report, inputs)
    config = TrainingConfig(**selected["config"])
    trainer_args = _trainer_settings(device, Path(output), False)
    output = Path(output).resolve()
    report = _report("test", config, inputs, device, tracking)
    report.update(
        fit_report_sha256=fit_sha,
        selected_checkpoint=selected["selected_checkpoint"],
        selected_checkpoint_sha256=selected["selected_checkpoint_sha256"],
        model_settings=selected["model_settings"],
        selection=selected["selection"],
    )
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    run = None
    try:
        test_loader = _loader(source, cache, "test", config)
        model = SyntheticForecastModule(
            _new_model(config.model, report["model_settings"]), use_future=config.model == _AUXILIARY,
            learning_rate=config.learning_rate, aux_weight=config.aux_weight,
        )
        report["parameter_count"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if "parameter_count" in selected and selected["parameter_count"] != report["parameter_count"]:
            raise ValueError("parameter count differs from the selected fit")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["state_dict"], strict=True)
        loggers, run = _tracking("test", output, config, report, tracking, wandb_project, variant)
        report["wandb"] = _run_identity(run)
        trainer_args.update(logger=loggers, default_root_dir=output)
        trainer = pl.Trainer(**trainer_args, enable_checkpointing=False)
        (metrics,) = trainer.test(model, dataloaders=test_loader, ckpt_path=None)
        if [row["sample_id"] for row in model.predictions] != inputs["split_sample_ids"]["test"]:
            raise RuntimeError("prediction order or test coverage differs from the source manifest")
        keys = (*_EPOCH_METRICS, "aux_mse") if config.model == _AUXILIARY else _EPOCH_METRICS
        test_metrics = {name: metrics[f"test/{name}"] for name in keys}
        test_metrics["sample_count"] = int(metrics["test/sample_count"])
        if test_metrics["sample_count"] != inputs["split_counts"]["test"]:
            raise RuntimeError("test metric denominator differs from the source manifest")
        if config.model == _AUXILIARY:
            test_metrics["aux_valid_count"] = int(metrics["test/aux_valid_count"])
        _write_json(output / "predictions.json", {"schema_version": 1, "records": model.predictions})
        report.update(status="passed", test_metrics=test_metrics, predictions="predictions.json",
                      metrics_csv="metrics/metrics.csv")
    except (OSError, KeyError, ValueError, RuntimeError, FloatingPointError) as exc:
        report["failure"] = str(exc)
    finally:
        report["elapsed_seconds"] = perf_counter() - start
        _write_json(output / "report.json", report)
        if run is not None:
            run.finish(exit_code=int(report["status"] != "passed"))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    train = stages.add_parser("fit")
    test = stages.add_parser("test")
    for stage in (train, test):
        stage.add_argument("--source-manifest", type=Path, required=True)
        stage.add_argument("--cache-manifest", type=Path, required=True)
        stage.add_argument("--output", type=Path, required=True)
        stage.add_argument("--device", required=True, help="cpu, cuda or cuda:<device-index>")
        stage.add_argument("--tracking", choices=_TRACKING_MODES, default="disabled")
        stage.add_argument("--wandb-project", default="synthetic-forecasting")
        stage.add_argument("--variant")
    train.add_argument("--model", choices=_ARCHITECTURES, required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--epochs", type=int, required=True)
    train.add_argument("--learning-rate", type=float, required=True)
    train.add_argument("--batch-size", type=int, required=True)
    train.add_argument("--aux-weight", type=float, required=True)
    train.add_argument("--num-workers", type=int, default=0)
    train.add_argument("--width", type=int, help="override the forecasting backbone's hidden width")
    train.add_argument("--depth", type=int, help="override the forecasting backbone's layer count")
    train.add_argument("--stop-on-overfit", action="store_true",
                       help="stop before the epoch limit after sustained train/validation divergence")
    test.add_argument("--fit-report", type=Path, required=True)
    args = parser.parse_args(argv)
    paths = (args.source_manifest, args.cache_manifest, args.output)
    options = dict(device=args.device, tracking=args.tracking, wandb_project=args.wandb_project,
                   variant=args.variant)
    try:
        if args.stage == "fit":
            config = TrainingConfig(
                args.model, args.seed, args.epochs, args.learning_rate, args.batch_size,
                args.aux_weight, args.num_workers, width=args.width, depth=args.depth,
                stop_on_overfit=args.stop_on_overfit,
            )
            report = fit(*paths, config=config, **options)
        else:
            report = evaluate(*paths, fit_report=args.fit_report, **options)
    except (KeyError, ValueError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(f"{args.stage} {report['status']}. Report: {args.output / 'report.json'}")
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
