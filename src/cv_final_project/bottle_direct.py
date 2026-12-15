"""Fit direct placement classifiers on current clips and score sealed selections."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from .bottle_dynamics import BATCH, TokenTransformer, _batches
from .bottle_dynamics_probe import (
    ARMS as DYNAMICS_ARMS, CONTROL_ARMS, METRICS, _load_evaluation,
)
from .bottle_oracle import (
    BOOTSTRAP_SEED, DRAW_COUNT, _data_summary, _tracked_run, bce, ci,
    group_bootstrap, scores, validation_threshold,
)
from .video.bottle_oracle_cache import FPS, LEADS, SPLIT_SEED, _sha256, git_revision, write_json

LEARNING_RATES = (0.0003, 0.001)
MAX_EPOCHS = 20
PATIENCE = 5
PRIMARY_LEAD = 16
REFERENCES = ("current", "transformer-combined")
REFERENCE_SHA256 = "ca0ae9b80d5d1e307ee7af3dc8fdb034d302ac4fe1864bb6fb28cc1edb267a34"
CACHE_PINS = {
    "development": "977583d61305ce9334932d73b6d1419766e3790539f8ae2dfe9cc4ade3717c13",
    "test": "c9747397ec7c39c328d1061eb4eb82e9836491eca3ce11956d866210854713c1",
}
EXPECTED_ATTEMPTS = {"train": 321, "validation": 81, "test": 60}
PROFILE_FIELDS = (
    "oracle_plan_sha256", "collection_manifest_sha256", "encoder",
    "encoder_revision", "encoder_source_revision", "encoder_runtime",
)


class CurrentClips(Dataset):
    def __init__(self, windows, oracle_current, labels):
        self.windows = windows
        self.oracle_current = oracle_current
        self.labels = labels

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        episode, row = self.windows[index]
        return (
            episode.array("tokens")[row].copy(), episode.array("current")[row].copy(),
            self.oracle_current[index], self.labels[index],
        )

    def scale(self):
        current = np.stack([episode.array("current")[row] for episode, row in self.windows])
        paired = np.concatenate((self.oracle_current, current), axis=1).astype(np.float64)
        return paired.mean(axis=0), np.maximum(paired.std(axis=0), 1e-6)


class DirectTransformer(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.backbone = TokenTransformer(dimension)
        self.head = nn.Linear(2 * dimension, 1)
        self.register_buffer("mean", torch.zeros(2 * dimension))
        self.register_buffer("scale", torch.ones(2 * dimension))

    def forward(self, tokens, current, oracle_current):
        residual = self.backbone(tokens, current)
        features = torch.cat((oracle_current, residual), dim=1)
        return self.head((features - self.mean) / self.scale).float().squeeze(1)


def _load_role(cache, plan, oracle, role):
    if _sha256(plan) != CACHE_PINS[role]:
        raise ValueError(f"unexpected {role} cache plan")
    rows, pooled, windows, identity = _load_evaluation(cache, plan, role, oracle)
    summaries = {
        split: _data_summary([row for row in rows if row["split"] == split])
        for split in sorted({row["split"] for row in rows})
    }
    expected = ("train", "validation") if role == "development" else ("test",)
    if {split: summary["attempts"] for split, summary in summaries.items()} != {
        split: EXPECTED_ATTEMPTS[split] for split in expected
    }:
        raise ValueError("unexpected classifier split membership")
    return rows, np.ascontiguousarray(pooled[:, 0]), windows, identity, summaries


def _dataset(rows, current, windows, split, lead):
    members = [i for i, row in enumerate(rows) if row["split"] == split]
    offsets = [i * len(LEADS) + LEADS.index(lead) for i in members]
    return CurrentClips(
        [windows[i] for i in offsets], np.ascontiguousarray(current[members, LEADS.index(lead)]),
        np.asarray([rows[i]["label"] for i in members], dtype=np.float32),
    )


def _epoch(model, batches, device, weights=None, optimizer=None, *, track_head_gradient=False):
    model.train(optimizer is not None)
    logits_all, labels_all = [], []
    weighted_sum = grad_sum = projection_grad_sum = head_grad_sum = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for tokens, current, oracle_current, labels in batches:
            tokens, current, oracle_current, labels = (
                x.to(device, non_blocking=True) for x in (tokens, current, oracle_current, labels)
            )
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(tokens if device.type == "cuda" else tokens.float(), current, oracle_current)
            if optimizer is not None:
                loss = F.binary_cross_entropy_with_logits(logits, labels.to(logits.dtype), reduction="none")
                weighted = loss * weights[labels.long()]
                optimizer.zero_grad(set_to_none=True)
                weighted.mean().backward()
                norm = nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True,
                )
                projection_grad_sum += float(model.backbone.input_projection.weight.grad.norm()) * len(labels)
                if track_head_gradient:
                    head_grad_sum += float(model.head.weight.grad.norm()) * len(labels)
                optimizer.step()
                weighted_sum += float(weighted.detach().sum())
                grad_sum += float(norm) * len(labels)
            logits_all.append(logits.detach().cpu().numpy())
            labels_all.append(labels.cpu().numpy())
    logits = np.concatenate(logits_all).astype(np.float64)
    labels = np.concatenate(labels_all)
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite classifier logits")
    stats = {"bce": float(bce(labels, logits).mean()), "logit_std": float(logits.std())}
    if optimizer is not None:
        stats.update(
            weighted_bce=weighted_sum / len(labels), gradient_norm=grad_sum / len(labels),
            projection_gradient_norm=projection_grad_sum / len(labels),
        )
    if track_head_gradient and optimizer is not None:
        stats["head_gradient_norm"] = head_grad_sum / len(labels)
    return stats, logits


def _state(model):
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def _candidate(train, validation, model, rate, device, workers, run, *,
               parameter_groups=None, epoch_zero=None, max_epochs=MAX_EPOCHS,
               min_epochs=0, patience=PATIENCE):
    optimizer = torch.optim.AdamW(
        model.parameters() if parameter_groups is None else parameter_groups,
        lr=rate, weight_decay=0.01,
    )
    rate_positive = float(train.labels.astype(np.float64).mean())
    weights = torch.tensor((0.5 / (1 - rate_positive), 0.5 / rate_positive), device=device)
    initial_projection = model.backbone.input_projection.weight.detach().clone()
    initial_head = model.head.weight.detach().clone()
    history, all_logits = [], []
    best_key = (float("inf"), 0, rate)
    for epoch in range(max_epochs + 1):
        if epoch == 0 and epoch_zero is not None:
            train_stats, val_stats, logits = epoch_zero
        else:
            train_stats, _ = _epoch(
                model, _batches(train, device, workers, SPLIT_SEED + epoch if epoch else None),
                device, weights, optimizer if epoch else None,
                track_head_gradient=parameter_groups is not None,
            )
            val_stats, logits = _epoch(model, _batches(validation, device, workers), device)
        projection_delta = float(
            (model.backbone.input_projection.weight.detach() - initial_projection).norm()
        )
        row = {
            "epoch": epoch,
            **{f"train_{k}": v for k, v in train_stats.items()},
            **{f"validation_{k}": v for k, v in val_stats.items()},
            "projection_change_l2": projection_delta,
        }
        if parameter_groups is not None:
            row["head_change_l2"] = float((model.head.weight.detach() - initial_head).norm())
        history.append(row)
        all_logits.append(logits)
        if run is not None:
            run.log(row, step=epoch)
        key = (val_stats["bce"], epoch, rate)
        if key < best_key:
            best_key, best_state = key, _state(model)
        if epoch >= min_epochs and epoch - best_key[1] >= patience:
            break
    if (history[-1]["projection_change_l2"] == 0.0
            or not any(row.get("train_projection_gradient_norm", 0.0) > 0 for row in history)
            or best_key[0] != history[best_key[1]]["validation_bce"]):
        raise ValueError("classifier backbone did not update or selection failed")
    return best_key, best_state, history, np.stack(all_logits)


def _fit_lead(rows, current, windows, identity, summaries, lead, output, mode, device, workers):
    output.mkdir()
    train = _dataset(rows, current, windows, "train", lead)
    validation = _dataset(rows, current, windows, "validation", lead)
    validation_rows = [row for row in rows if row["split"] == "validation"]
    dimension = train.oracle_current.shape[-1]
    mean, scale = train.scale()
    started = time.monotonic()
    candidates, run_urls = [], {}
    for rate in LEARNING_RATES:
        torch.manual_seed(SPLIT_SEED)
        model = DirectTransformer(dimension).to(device)
        model.mean.copy_(torch.as_tensor(mean, device=device))
        model.scale.copy_(torch.as_tensor(scale, device=device))
        parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        config = {
            **identity, "git_revision": git_revision(), "seed": SPLIT_SEED,
            "parameters": parameters, "lead_frames": lead, "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE, "learning_rate": rate, "weight_decay": 0.01,
            "batch": BATCH, "gradient_clip_norm": 1.0, "optimizer": "AdamW",
            "selection_metric": "unweighted validation BCE", "class_balanced_bce": True,
            "normalization": "train current mean and std for each slot, fixed",
            "provenance": summaries, "device": str(device), "workers": workers,
            "torch": torch.__version__, "numpy": np.__version__,
            "wandb": version("wandb") if mode != "disabled" else None,
        }
        prefix = f"lr{rate:g}"
        with _tracked_run(mode, "train", f"direct-transformer-lead{lead:02d}f-{prefix}", config, output) as run:
            key, state, history, val_logits = _candidate(train, validation, model, rate, device, workers, run)
            if run is not None:
                run.summary["selected_epoch"] = key[1]
                run.summary["selected_validation_bce"] = key[0]
                run_urls[prefix] = run.url
        write_json(output / f"{prefix}-curves.json", history)
        np.save(output / f"{prefix}-validation-logits.npy", val_logits, allow_pickle=False)
        candidates.append((key, state, history, val_logits))

    (loss, epoch, rate), state, history, val_logits = min(candidates, key=lambda entry: entry[0])
    validation_logits = val_logits[epoch]
    threshold = validation_threshold(validation.labels.astype(np.int8), validation_logits)
    checkpoint = output / "classifier.pt"
    torch.save(state, checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    _, replay = _epoch(model, _batches(validation, device, workers), device)
    if not np.array_equal(replay, validation_logits):
        raise ValueError("selected checkpoint did not replay the same validation logits")
    np.savez_compressed(
        output / "selected-validation.npz",
        logits=validation_logits, labels=validation.labels,
        episode_ids=np.asarray([row["episode_id"] for row in validation_rows]),
        groups=np.asarray([row["group_id"] for row in validation_rows]),
    )
    item = {
        "git_revision": git_revision(), "cache": identity, "splits": summaries,
        "lead_frames": lead, "dimension": dimension, "parameters": parameters,
        "backbone_parameters": sum(p.numel() for p in model.backbone.parameters()),
        "rate": rate, "epoch": epoch, "validation_bce": loss, "threshold_logit": threshold,
        "validation": scores(validation.labels.astype(np.int8), validation_logits, threshold),
        "selected_projection_change_l2": history[epoch]["projection_change_l2"],
        "final_projection_change_l2": history[-1]["projection_change_l2"],
        "selected_logit_std": float(validation_logits.std()),
        "final_epoch": history[-1]["epoch"], "final_validation_bce": history[-1]["validation_bce"],
        "final_train_bce": history[-1]["train_bce"], "selected_train_bce": history[epoch]["train_bce"],
        "checkpoint_replay_exact": True, "wandb_urls": run_urls,
        "files_sha256": {path.name: _sha256(path) for path in sorted(output.iterdir()) if path.is_file()},
        "wall_seconds": time.monotonic() - started,
    }
    write_json(output / "selection.json", item)
    print(f"lead {lead / FPS:g} s selected epoch {epoch} at {rate:g}, validation BCE {loss:.6f}", flush=True)


def fit(cache, plan, oracle, lead_list, output, mode, device, workers):
    if len(set(lead_list)) != len(lead_list):
        raise ValueError("cannot fit the same lead twice in one launch")
    rows, current, windows, identity, summaries = _load_role(cache, plan, oracle, "development")
    for lead in lead_list:
        _fit_lead(rows, current, windows, identity, summaries, lead,
                  output / f"lead-{lead:02d}", mode, device, workers)


def _selections(directory, digests):
    expected = {f"lead-{lead:02d}" for lead in LEADS}
    if set(digests) != expected:
        raise ValueError("incomplete selection digest coverage")
    selections = []
    for lead in LEADS:
        name = f"lead-{lead:02d}"
        path = directory / name / "selection.json"
        if _sha256(path) != digests[name]:
            raise ValueError(f"selection digest differs for {name}")
        record = json.loads(path.read_text())
        if record["lead_frames"] != lead or record["cache"]["role"] != "development":
            raise ValueError(f"selection role or lead differs for {name}")
        for filename, digest in record["files_sha256"].items():
            if Path(filename).name != filename or _sha256(path.parent / filename) != digest:
                raise ValueError(f"selection artifact digest differs for {name}: {filename}")
        if "classifier.pt" not in record["files_sha256"]:
            raise ValueError(f"selection does not bind classifier checkpoint for {name}")
        selections.append(record)
    if (len({r["git_revision"] for r in selections}) != 1
            or any(r["cache"] != selections[0]["cache"] for r in selections)):
        raise ValueError("selections disagree about fitting source or development cache")
    return selections


def seal(directory):
    files = {f"lead-{lead:02d}": _sha256(directory / f"lead-{lead:02d}" / "selection.json")
             for lead in LEADS}
    selections = _selections(directory, files)
    write_json(directory / "selection.json", {
        "selections": files, "git_revision": selections[0]["git_revision"],
        "development_cache": selections[0]["cache"],
    })


def _comparisons(labels, groups, logits, thresholds, draws, names=("direct", *REFERENCES)):
    group_rows = [np.flatnonzero(groups == name) for name in sorted(set(groups))]
    expected_draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        len(group_rows), size=(DRAW_COUNT, len(group_rows)),
    )
    if not np.array_equal(draws, expected_draws):
        raise ValueError("paired scene draws differ from the reference")
    curves = group_bootstrap(labels, group_rows, draws, logits, thresholds)
    absolute, differences = [], []
    for j, lead in enumerate(LEADS):
        points = [scores(labels, row[j], threshold[j]) for row, threshold in zip(logits, thresholds, strict=True)]
        for a, name in enumerate(names):
            absolute.append({
                "arm": name, "lead_frames": lead, "lead_s": lead / FPS, **points[a],
                "ci95": {metric: ci(curves[:, a, j, k]) for k, metric in enumerate(METRICS)},
            })
        for a, reference in enumerate(names[1:], start=1):
            differences.append({
                "arm": names[0], "reference": reference, "lead_frames": lead, "lead_s": lead / FPS,
                "primary": lead == PRIMARY_LEAD,
                **{metric: {
                    "gain": points[0][metric] - points[a][metric],
                    "ci95": ci(curves[:, 0, j, k] - curves[:, a, j, k]),
                } for k, metric in enumerate(METRICS)},
            })
    return absolute, differences, curves


def score(cache, plan, oracle, directory, reviewed_digest, reference, output, mode, device, workers):
    selection_path = directory / "selection.json"
    if _sha256(selection_path) != reviewed_digest:
        raise ValueError("aggregate selection differs from approved digest")
    seal_data = json.loads(selection_path.read_text())
    selections = _selections(directory, seal_data["selections"])
    if git_revision() != seal_data["git_revision"] or any(
        item["git_revision"] != seal_data["git_revision"] or item["cache"] != seal_data["development_cache"]
        for item in selections
    ):
        raise ValueError("scoring source or selection does not match aggregate seal")
    rows, current, windows, identity, summaries = _load_role(cache, plan, oracle, "test")
    if any(seal_data["development_cache"][key] != identity[key] for key in PROFILE_FIELDS):
        raise ValueError("test cache and development cache provenance differ")
    if _sha256(reference) != REFERENCE_SHA256:
        raise ValueError("reference predictions digest differs from #74")
    ids = np.asarray([row["episode_id"] for row in rows])
    labels = np.asarray([row["label"] for row in rows], dtype=np.int8)
    groups = np.asarray([row["group_id"] for row in rows])
    indexes = [(CONTROL_ARMS + DYNAMICS_ARMS).index(name) for name in REFERENCES]
    with np.load(reference, allow_pickle=False) as saved:
        if not all(np.array_equal(data, saved[key]) for key, data in
                   (("episode_ids", ids), ("labels", labels), ("groups", groups))):
            raise ValueError("test membership differs from #74")
        ref_logits, ref_thresholds, ref_curves, draws = (
            saved["logits"][indexes], saved["thresholds"][indexes], saved["curves"][:, indexes],
            saved["draws"],
        )
    by_lead, by_threshold = [], []
    for lead, item in zip(LEADS, selections, strict=True):
        model = DirectTransformer(item["dimension"]).to(device)
        checkpoint = directory / f"lead-{lead:02d}" / "classifier.pt"
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        ds = _dataset(rows, current, windows, "test", lead)
        _, logits = _epoch(model, _batches(ds, device, workers), device)
        by_lead.append(logits)
        by_threshold.append(item["threshold_logit"])
    logits = np.concatenate(([by_lead], ref_logits))
    thresholds = np.concatenate(([by_threshold], ref_thresholds))
    absolute, differences, curves = _comparisons(labels, groups, logits, thresholds, draws)
    if not np.array_equal(curves[:, 1:], ref_curves, equal_nan=True):
        raise ValueError("reference scene curves failed exact replay")
    output.mkdir()
    np.savez_compressed(output / "predictions-and-bootstrap.npz", episode_ids=ids, groups=groups,
                        labels=labels, logits=logits, thresholds=thresholds, curves=curves, draws=draws)
    results = {
        "git_revision": git_revision(), "cache": identity, "selection_sha256": reviewed_digest,
        "reference_sha256": REFERENCE_SHA256, "test": summaries["test"], "absolute": absolute,
        "differences": differences,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": DRAW_COUNT,
                      "usable": int(np.isfinite(curves[:, 0, 0, 0]).sum())},
        "predictions_sha256": _sha256(output / "predictions-and-bootstrap.npz"),
    }
    with _tracked_run(mode, "test", "direct-transformer-matched", {
        **identity, "git_revision": git_revision(), "selection_sha256": reviewed_digest,
        "reference_sha256": REFERENCE_SHA256, "test": summaries["test"],
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": DRAW_COUNT,
    }, output) as run:
        if run is not None:
            for j, lead in enumerate(LEADS):
                run.log({
                    "lead_s": lead / FPS,
                    **{f"{row['arm']}/{metric}": row[metric]
                       for row in absolute if row["lead_frames"] == lead
                       for metric in (*METRICS, "sensitivity", "specificity")},
                }, step=j)
            results["wandb_url"] = run.url
    write_json(output / "results.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "score"):
        command = commands.add_parser(name)
        command.add_argument("cache", type=Path)
        command.add_argument("plan", type=Path)
        command.add_argument("oracle", type=Path)
        command.add_argument("output", type=Path)
        command.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
        command.add_argument("--workers", type=int, default=2)
        command.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
        if name == "fit":
            command.add_argument("--leads", type=int, choices=LEADS, nargs="+", required=True)
        else:
            command.add_argument("--selection", type=Path, required=True)
            command.add_argument("--reviewed-digest", required=True)
            command.add_argument("--reference", type=Path, required=True)
    commands.add_parser("seal").add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "seal":
        seal(args.directory)
        return
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    if args.command == "fit":
        fit(args.cache, args.plan, args.oracle, args.leads, args.output, args.wandb, device, args.workers)
    else:
        score(args.cache, args.plan, args.oracle, args.selection, args.reviewed_digest, args.reference,
              args.output, args.wandb, device, args.workers)


if __name__ == "__main__":
    main()
