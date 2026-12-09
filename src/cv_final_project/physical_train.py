"""Paired train/validation physical forecasting, using the existing Lightning loop."""
import argparse
import os
from pathlib import Path
import random
import subprocess
from uuid import uuid4

import lightning.pytorch as pl
from lightning.pytorch.loggers import CSVLogger, WandbLogger
import numpy as np
import torch
from torch.utils.data import Dataset

from .physical_data import GROUPS, load, metrics
from .raw_train import Experiment, make_loader, move, read, save
from .raw_tokens import TokenHead, mapped, shared_digest
from .video.collection import digest


def normalization(train):
    y = np.asarray([r["future_cm"] for r in train])
    mean, std = y.mean(0), y.std(0)
    if mean.shape != (7,) or not np.isfinite(mean + std).all() or (std <= 0).any():
        raise ValueError("invalid training scale")
    return mean, std


class States(Dataset):
    def __init__(self, rows, records, scale, auxiliary):
        self.rows, self.records, self.scale, self.auxiliary = rows, records, scale, auxiliary
        mean, std = scale
        self.targets = torch.tensor((np.asarray([r["future_cm"] for r in records]) - mean) / std,
                                    dtype=torch.float32)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        source = self.rows[row["episode_id"]]
        x = mapped(source["path"])
        if x.dtype != np.float16 or tuple(x.shape) != tuple(source["shape"]):
            raise ValueError("invalid token array")
        i = row["cutoff_frame"] // 16
        item = dict(index=index, x=torch.from_numpy(x[i].copy()), target=self.targets[index])
        if self.auxiliary:
            item["future"] = torch.from_numpy(x[i + 4].copy())
        return item


def losses(model, batch):
    prediction, future = model(batch["x"].float())
    prediction = prediction.float()
    squared = (prediction - batch["target"]).square()
    grouped = torch.stack([squared[:, s].mean(1) for s in GROUPS.values()]).mean(0)
    mse = persistence = None
    if future is not None:
        target = batch["future"].float()
        mse = (future.float() - target).square().mean((1, 2))
        persistence = (batch["x"].float() - target).square().mean((1, 2))
    return prediction, squared, grouped, mse, persistence


class PhysicalExperiment(Experiment):
    losses_for_batch = staticmethod(losses)

    def probe_metrics(self):
        values = super().probe_metrics()
        values["probe_state_norm"] = values.pop("probe_cls_norm")
        return values

    def selection(self, metrics):
        key = "train_mean_cm" if self.args.tiny else "val_mean_cm"
        return "negative_" + key, -metrics[key]

    @torch.no_grad()
    def evaluation(self, loader, unused, context):
        predictions, primary, mse, persistence = [], [], [], []
        for batch in loader:
            with context():
                pred, _, loss, aux, baseline = losses(self.model, move(batch, self.device))
            predictions.extend(pred.cpu().numpy())
            primary.extend(loss.tolist())
            if aux is not None:
                mse.extend(aux.tolist())
                persistence.extend(baseline.tolist())
        mean, std = loader.dataset.scale
        cm = np.asarray(predictions) * std + mean
        records = loader.dataset.records
        result = metrics(cm, records)
        result["standardized_mse"] = float(np.mean(primary))
        if mse:
            result.update(aux_mse=float(np.mean(mse)), persistence_mse=float(np.mean(persistence)),
                          skill=float(1 - np.mean(mse) / np.mean(persistence)))
        result["loss"] = result["standardized_mse"] + self.args.coefficient * result.get("aux_mse", 0.)
        rows = [dict(episode_id=r["episode_id"], cutoff_frame=r["cutoff_frame"], scene_id=r["scene_id"],
                     **{f"pred_cm_{j}": v for j, v in enumerate(p)}) for r, p in zip(records, cm, strict=True)]
        return result, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "states", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arm", choices=("direct", "aux"), required=True)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="cpu")
    parser.add_argument("--wandb", choices=("online", "disabled"), default="disabled")
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args(argv)
    args.epochs = args.epochs if args.epochs is not None else (30 if args.tiny else 40)
    if args.epochs < 1:
        raise ValueError("positive epoch budget required")
    args.seed, args.lr, args.weight_decay = 2026, .0001, .01
    args.batch_size, args.patience, args.coefficient = 8, 8, 1.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    pl.seed_everything(args.seed, workers=True)
    rows, records = load(args.manifest, args.states)
    train = [r for r in records if r["split"] == "train"]
    scale = normalization(train)
    if args.tiny:
        train = random.Random(args.seed).sample(train, 64)
    splits = {"train": train}
    if not args.tiny:
        splits["val"] = [r for r in records if r["split"] == "val"]
    auxiliary = args.arm == "aux"
    datasets = {k: States(rows, subset, scale, auxiliary) for k, subset in splits.items()}
    model = TokenHead(auxiliary=auxiliary, outputs=7)
    config = dict(vars(args), manifest=str(args.manifest), states=str(args.states), output=str(args.output),
                  manifest_sha256=digest(args.manifest), states_sha256=digest(args.states),
                  git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  lock_sha256=digest(Path(__file__).resolve().parents[2] / "training/uv.lock"),
                  torch=str(torch.__version__), lightning=pl.__version__,
                  hardware=torch.cuda.get_device_name(0) if args.device == "gpu" else "cpu",
                  precision="bf16-mixed" if args.device == "gpu" else "32-true", horizon_frames=64,
                  effective_batch=64, clip_norm=1., optimizer="AdamW", warmup_fraction=.05,
                  depth=2, heads=16, width=1024, ff=4096, dropout=.1, augmentation="none",
                  parameters=sum(p.numel() for p in model.parameters()), shared_sha256=shared_digest(model),
                  selection="first minimum equal-group mean cm on " + ("tiny train" if args.tiny else "validation"),
                  train_mean_cm=scale[0].tolist(), train_std_cm=scale[1].tolist(),
                  windows={k: len(v) for k, v in splits.items()})
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "config.json", config)
    save(args.output / "persistence.json", {
        k: metrics(np.asarray([r["current_cm"] for r in subset]), subset) for k, subset in splits.items()})
    loggers = [CSVLogger(str(args.output), name="history")]
    if args.wandb == "online":
        stage = "tiny" if args.tiny else "train"
        name = f"{stage}-tokens-moderate-physical-{args.arm}-h64-seed{args.seed}-{uuid4().hex[:8]}"
        logger = WandbLogger(entity="cv-final-project", project="libero-forecasting", name=name,
                             save_dir=str(args.output), config=config)
        save(args.output / "wandb.json", dict(url=logger.experiment.url, id=logger.experiment.id))
        loggers.append(logger)
    probe_ids = random.Random(args.seed).sample(range(len(train)), args.batch_size)
    save(args.output / "probe.json", [train[i] for i in probe_ids])
    probe = torch.utils.data.default_collate([datasets["train"][i] for i in probe_ids])
    evaluations = {k: (make_loader(data, args), None) for k, data in datasets.items()}
    exp = PhysicalExperiment(args, model, evaluations, probe)
    trainer = pl.Trainer(accelerator=args.device, devices=1, precision=config["precision"],
                         max_epochs=args.epochs, accumulate_grad_batches=8, gradient_clip_val=1.,
                         logger=loggers, enable_checkpointing=False, enable_progress_bar=False,
                         deterministic=True, inference_mode=False)
    trainer.fit(exp, make_loader(datasets["train"], args, True))
    if not (args.output / "last.json").exists():
        raise RuntimeError("training ended early")
    best = read(args.output / "best.json")
    save(args.output / "selection.json", dict(epoch=exp.best_epoch, mean_cm=-exp.best,
         config=digest(args.output / "config.json"), predictions=digest(args.output / "predictions.csv"),
         checkpoint=digest(args.output / "best.pt"), steps=best["step"]))
    for logger in loggers:
        logger.finalize("success")


if __name__ == "__main__":
    main()
