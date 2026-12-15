"""Fit a frozen-feature +2 s dynamics model using development scenes only."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .bottle_oracle import _tracked_run
from .video.bottle_oracle_cache import FRAMES, FUTURE_OFFSET, SPLIT_SEED, _sha256, git_revision, write_json

FAMILIES = ("mlp", "transformer")
LEARNING_RATES = (0.0003, 0.001)
INITIAL_EPOCHS = 12
MAX_EPOCHS = 36
BATCH = 32


@dataclass(frozen=True)
class Episode:
    directory: Path
    row: dict
    overlay_directory: Path | None = None

    def array(self, name):
        directory = self.overlay_directory or self.directory
        path = (directory / self.row[name]).resolve()
        if path.parent != directory:
            raise ValueError("cache filename escapes shard")
        return _array(path)


@lru_cache(maxsize=48)
def _array(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def load_role(cache, plan_path, role):
    """Bind the complete role manifests and reject mixed or incomplete shards."""
    plan = json.loads(plan_path.read_text())
    plan_sha = _sha256(plan_path)
    paths = sorted(Path(cache).resolve().glob("shard-*/cache.json"))
    manifests = [json.loads(path.read_text()) for path in paths]
    if (plan["role"] != role or not manifests or len(paths) != plan["shard_count"]
            or {m["shard_index"] for m in manifests} != set(range(len(paths)))
            or any(m["role"] != role or m["shard_count"] != len(paths) or m["plan_sha256"] != plan_sha
                   for m in manifests)
            or len({m["revision"] for m in manifests}) != 1
            or any(m["runtime"] != manifests[0]["runtime"] for m in manifests)):
        raise ValueError("invalid or incomplete cache role")
    episodes = [Episode(path.parent, row) for path, m in zip(paths, manifests, strict=True)
                for row in m["episodes"]]
    if len({e.row["episode_id"] for e in episodes}) != len(episodes):
        raise ValueError("duplicate cache episode")
    planned = {row["episode_id"]: row for row in plan["episodes"]}
    if set(planned) != {e.row["episode_id"] for e in episodes}:
        raise ValueError("cache membership differs from dynamics plan")
    for e in episodes:
        row = e.row
        if any(row[key] != value for key, value in planned[row["episode_id"]].items()):
            raise ValueError(f"cache row differs from dynamics plan: {row['episode_id']}")
        ends = row["current_ends"]
        if (sorted(set(ends)) != ends or min(ends) < FRAMES - 1
                or [end + FUTURE_OFFSET for end in ends] != row["future_ends"]
                or row["split"] not in (("train", "validation") if role == "development" else ("test",))
                or any(type(i) is not int or not 0 <= i < len(ends)
                       for i in row["dense_indices"] + row["evaluation_indices"])
                or (role == "test" and row["dense_indices"])):
            raise ValueError(f"invalid episode windows: {row['episode_id']}")
    manifest_digests = {path.parent.name: _sha256(path) for path in paths}
    identity = {
        "role": role,
        "plan_sha256": plan_sha,
        "oracle_plan_sha256": plan["oracle_plan_sha256"],
        "collection_manifest_sha256": plan["collection_manifest_sha256"],
        "encoder": plan["encoder"], "encoder_revision": plan["encoder_revision"],
        "encoder_source_revision": manifests[0]["revision"],
        "encoder_runtime": manifests[0]["runtime"],
        "shards_sha256": manifest_digests,
        "identity_sha256": hashlib.sha256(json.dumps(manifest_digests, sort_keys=True).encode()).hexdigest(),
    }
    return sorted(episodes, key=lambda e: e.row["episode_id"]), identity


class Windows(Dataset):
    def __init__(self, windows, tokens):
        self.windows, self.tokens = windows, tokens
        if not windows:
            raise ValueError("empty windows")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        episode, row_index = self.windows[index]
        current = episode.array("current")[row_index].copy()
        target = episode.array("future")[row_index].copy()
        inputs = episode.array("tokens")[row_index].copy() if self.tokens else current
        return inputs, current, target


def build_model(family, dimension):
    if family == "mlp":
        return ResidualMLP(dimension)
    if family == "transformer":
        return TokenTransformer(dimension)
    raise ValueError(f"unknown dynamics family: {family}")


class ResidualMLP(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.hidden = nn.Sequential(
            nn.Linear(dimension, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(),
        )
        self.readout = nn.Linear(512, dimension)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, inputs, current):
        return current + self.readout(self.hidden(inputs)).float()


class TokenTransformer(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        width, heads = 256, 8
        self.input_projection = nn.Linear(dimension, width)
        self.queries = nn.Parameter(torch.randn(16, width) * 0.02)
        self.cross_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.blocks = nn.Sequential(*[
            nn.TransformerEncoderLayer(
                width, heads, 4 * width, dropout=0, activation="gelu",
                batch_first=True, norm_first=True,
            ) for _ in range(2)
        ])
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width, dimension)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def encode(self, inputs):
        tokens = self.input_projection(inputs)
        queries = self.queries.expand(tokens.shape[0], -1, -1)
        attended, _ = self.cross_attention(queries, tokens, tokens, need_weights=False)
        latent = self.blocks(queries + attended)
        return self.norm(latent).mean(dim=1)

    def forward(self, inputs, current):
        return current + self.readout(self.encode(inputs)).float()


def metrics(prediction, target):
    return (prediction - target).square().mean(dim=-1), F.cosine_similarity(prediction, target)


def _windows(episodes, split, indices):
    return [(episode, index) for episode in episodes if episode.row["split"] == split
            for index in episode.row[indices]]


def _batches(dataset, device, workers, seed=None):
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(
        dataset, batch_size=BATCH, shuffle=seed is not None, generator=generator,
        num_workers=workers, pin_memory=device.type == "cuda",
    )


def _predict(model, inputs, current, device):
    inputs = inputs.to(device, non_blocking=True)
    current = current.to(device, non_blocking=True)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model(inputs if device.type == "cuda" else inputs.float(), current)


def _epoch(model, batches, device, optimizer=None):
    model.train(optimizer is not None)
    totals = torch.zeros(5, dtype=torch.float64, device=device)
    count = 0
    with torch.set_grad_enabled(optimizer is not None):
        for inputs, current, target in batches:
            target = target.to(device, non_blocking=True)
            current = current.to(device, non_blocking=True)
            prediction = _predict(model, inputs, current, device)
            mse, cosine = metrics(prediction, target)
            persistence_mse, persistence_cosine = metrics(current, target)
            grad_norm = torch.zeros((), device=device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                mse.mean().backward()
                grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            totals += torch.stack([
                mse.detach().sum(), cosine.detach().sum(),
                persistence_mse.sum(), persistence_cosine.sum(), grad_norm * len(target),
            ]).to(torch.float64)
            count += len(target)
    names = ("mse", "cosine", "persistence_mse", "persistence_cosine", "gradient_norm")
    outcomes = dict(zip(names, (totals / count).tolist(), strict=True))
    if not np.isfinite(list(outcomes.values())).all():
        raise ValueError("nonfinite dynamics metric")
    return outcomes


def _membership(windows):
    return [
        {"episode_id": episode.row["episode_id"], "group_id": episode.row["group_id"],
         "current_end": episode.row["current_ends"][index], "label": episode.row["label"]}
        for episode, index in windows
    ]


def fit(cache, plan, family, output, mode, device, workers):
    episodes, identity = load_role(cache, plan, "development")
    train = Windows(_windows(episodes, "train", "dense_indices"), family == "transformer")
    validation = Windows(_windows(episodes, "validation", "dense_indices"), family == "transformer")
    output.mkdir(parents=True, exist_ok=False)
    for split, dataset in (("train", train), ("validation", validation)):
        write_json(output / f"{split}-membership.json", _membership(dataset.windows))
    config = {
        **identity, "git_revision": git_revision(), "family": family, "seed": SPLIT_SEED,
        "torch": torch.__version__, "numpy": np.__version__, "wandb": version("wandb") if mode != "disabled" else None,
        "device": str(device), "batch": BATCH, "learning_rates": LEARNING_RATES,
        "optimizer": "AdamW, betas .9/.999, epsilon 1e-8, weight decay .01",
        "gradient_norm_clip": 1.0, "initial_epochs": INITIAL_EPOCHS, "max_epochs": MAX_EPOCHS,
        "continuation": "Best epoch >=10 and epoch-12 validation MSE <= 99.5% of epoch 8",
        "train_pairs": len(train), "validation_pairs": len(validation),
        "train_membership_sha256": _sha256(output / "train-membership.json"),
        "validation_membership_sha256": _sha256(output / "validation-membership.json"),
    }
    dimension = train[0][1].shape[0]
    config["dimension"] = dimension
    validation_batches = _batches(validation, device, workers)
    histories = {}
    best = (float("inf"), 0, 0)
    candidates = {}
    checkpoint = output / "dynamics.pt"
    start = time.monotonic()
    with _tracked_run(mode, "train", f"{family}-dynamics", config, output) as run:
        def record(model, learning_rate, epoch, train_result):
            nonlocal best
            validation_result = _epoch(model, validation_batches, device)
            if epoch == 0 and validation_result["mse"] != validation_result["persistence_mse"]:
                raise ValueError("zero-initialized predictor differs from persistence")
            row = {"epoch": epoch, "train": train_result, "validation": validation_result}
            histories[learning_rate].append(row)
            candidate = (validation_result["mse"], epoch, learning_rate)
            if candidate < best:
                best = candidate
                torch.save(model.state_dict(), checkpoint)
            if run is not None:
                run.log({
                    f"lr_{learning_rate:g}/epoch": epoch,
                    **{f"lr_{learning_rate:g}/{split}_{metric}": val
                       for split in ("train", "validation") for metric, val in row[split].items()},
                })
            print(json.dumps({"learning_rate": learning_rate, **row}), flush=True)

        def train_epochs(model, optimizer, learning_rate, first, last):
            for epoch in range(first, last + 1):
                train_batches = _batches(train, device, workers, SPLIT_SEED + epoch)
                record(model, learning_rate, epoch, _epoch(model, train_batches, device, optimizer))

        for learning_rate in LEARNING_RATES:
            torch.manual_seed(SPLIT_SEED)
            model = build_model(family, dimension).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
            histories[learning_rate] = []
            record(model, learning_rate, 0, _epoch(model, _batches(train, device, workers), device))
            train_epochs(model, optimizer, learning_rate, 1, INITIAL_EPOCHS)
            candidates[learning_rate] = (model, optimizer)
        _, best_epoch, best_lr = best
        winner = histories[best_lr]
        continuation = best_epoch >= 10 and winner[12]["validation"]["mse"] <= 0.995 * winner[8]["validation"]["mse"]
        if continuation:
            model, optimizer = candidates[best_lr]
            train_epochs(model, optimizer, best_lr, INITIAL_EPOCHS + 1, MAX_EPOCHS)
        best_mse, best_epoch, best_lr = best
        selected_model = build_model(family, dimension).to(device)
        selected_model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        reload_metrics = _epoch(selected_model, validation_batches, device)
        if not np.isclose(reload_metrics["mse"], best_mse, rtol=1e-6, atol=1e-10):
            raise ValueError("selected dynamics checkpoint failed validation replay")
        selection = {
            **config, "checkpoint_sha256": _sha256(checkpoint), "selected_epoch": best_epoch,
            "selected_lr": best_lr, "validation": reload_metrics,
            "continued": continuation, "parameters": sum(p.numel() for p in selected_model.parameters()),
            "elapsed_seconds": time.monotonic() - start,
        }
        if run is not None:
            for item in ("selected_epoch", "selected_lr", "validation", "continued"):
                run.summary[item] = selection[item]
            selection["wandb_url"] = run.url
    write_json(output / "curves.json", histories)
    write_json(output / "selection.json", selection)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("family", choices=FAMILIES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    args = parser.parse_args()
    fit(args.cache, args.plan, args.family, args.output, args.wandb, torch.device(args.device), args.workers)


if __name__ == "__main__":
    main()
