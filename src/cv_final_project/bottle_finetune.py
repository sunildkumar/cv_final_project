"""Continue a sealed bottle forecast probe with joint endpoint supervision."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np
import torch

from .bottle_direct import (
    BATCH, MAX_EPOCHS, PATIENCE, PROFILE_FIELDS, CurrentClips, DirectTransformer, _candidate, _comparisons,
    _dataset, _epoch, _load_role, _selections, seal,
)
from .bottle_dynamics import TokenTransformer, _batches, _predict
from .bottle_dynamics_probe import METRICS, _selected_arms
from .bottle_oracle import (
    BOOTSTRAP_SEED, DRAW_COUNT, _tracked_run, bce, scores, validation_threshold,
)
from .video.bottle_oracle_cache import FPS, LEADS, SPLIT_SEED, _sha256, git_revision, write_json

BODY_RATES = (1e-5, 3e-5)
HEAD_RATE = 3e-4
PARITY_ATOL = 1e-12
FROZEN_SELECTION = "83100e41efd1e6957c10e4d08ced9cf36c9b2b311f83dca24f5c9c57a34eb41c"
DIRECT_PREDICTIONS = "a085ed2a3313434e859b626e2d9d8d2d532bd314b8b9dafa34833b50d1ee395d"
NAMES = ("finetuned", "transformer-combined", "direct")


class StagedTransformer(DirectTransformer):
    def __init__(self, dimension):
        super().__init__(dimension)
        self.head.double()
        self.mean = self.mean.double()
        self.scale = self.scale.double()

    def forward(self, tokens, current, oracle_current):
        prediction = self.backbone(tokens, current)
        features = torch.cat((oracle_current, prediction), dim=1).double()
        return self.head((features - self.mean) / self.scale).squeeze(1)


def _initialize(dimension, backbone, probe, device):
    model = StagedTransformer(dimension).to(device)
    model.backbone.load_state_dict(backbone)
    with torch.no_grad():
        model.mean.copy_(torch.as_tensor(probe["mean"], device=device))
        model.scale.copy_(torch.as_tensor(probe["scale"], device=device))
        model.head.weight.copy_(torch.as_tensor(probe["weights"][:-1], device=device))
        model.head.bias.copy_(torch.as_tensor(probe["weights"][-1:], device=device))
    return model


def _parity(actual, expected):
    error = float(np.max(np.abs(actual - expected)))
    if not np.isfinite(error) or error > PARITY_ATOL:
        raise ValueError(f"frozen probe replay max absolute logit error {error:g} exceeds {PARITY_ATOL:g}")
    return error


def _logits(features, probe):
    return (features - probe["mean"]) / probe["scale"] @ probe["weights"][:-1] + probe["weights"][-1]


def _frozen_forecasts(backbone, windows, current, device, workers):
    dimension = current.shape[-1]
    dataset = CurrentClips(windows, current.reshape(-1, dimension), np.zeros(len(windows), dtype=np.float32))
    predictor = TokenTransformer(dimension).to(device).eval().requires_grad_(False)
    predictor.load_state_dict(backbone)
    with torch.inference_mode():
        forecasts = [
            _predict(predictor, tokens, pooled, device).cpu().numpy()
            for tokens, pooled, _, _ in _batches(dataset, device, workers)
        ]
    return np.concatenate(forecasts).reshape(current.shape)


def _stats(ds, logits):
    return {"bce": float(bce(ds.labels, logits).mean()), "logit_std": float(logits.std())}


def _fit_lead(data, forecasts, replay, backbone, frozen_record, probe_dir,
              lead, output, mode, device, workers):
    rows, current, windows, identity, summaries = data
    output.mkdir()
    train, val = (_dataset(rows, current, windows, split, lead) for split in ("train", "validation"))
    with np.load(probe_dir / frozen_record["checkpoint"], allow_pickle=False) as saved:
        probe = dict(saved)
    j = LEADS.index(lead)
    features = np.concatenate((current[:, j], forecasts[:, j]), axis=1).astype(np.float64)
    is_train = np.asarray([row["split"] == "train" for row in rows])
    baseline_train = _logits(features[is_train], probe)
    baseline_val = _logits(features[~is_train], probe)
    baseline_bce = _stats(val, baseline_val)["bce"]
    frozen_threshold = frozen_record["threshold_logit"]
    baseline_threshold = validation_threshold(val.labels.astype(np.int8), baseline_val)
    if (abs(baseline_bce - frozen_record["validation_bce"]) > 1e-12
            or abs(baseline_threshold - frozen_threshold) > 1e-12
            or scores(val.labels.astype(np.int8), baseline_val, baseline_threshold)
            != frozen_record["validation"]):
        raise ValueError("sealed frozen probe statistics do not replay")

    started = time.monotonic()
    dimension = train.oracle_current.shape[-1]
    model = _initialize(dimension, backbone, probe, device)
    replay_features = np.concatenate((current[:, j], replay[:, j]), axis=1).astype(np.float64)
    replay_train = _logits(replay_features[is_train], probe)
    replay_val = _logits(replay_features[~is_train], probe)
    per_lead_train, per_lead_val = (
        _epoch(model, _batches(ds, device, workers), device)[1] for ds in (train, val)
    )
    parity = {
        "train_max_abs": _parity(replay_train, baseline_train),
        "validation_max_abs": _parity(replay_val, baseline_val),
        "per_lead_train_max_abs": float(np.max(np.abs(per_lead_train - baseline_train))),
        "per_lead_validation_max_abs": float(np.max(np.abs(per_lead_val - baseline_val))),
    }
    val_rows = [row for row in rows if row["split"] == "validation"]
    ids = np.asarray([row["episode_id"] for row in val_rows])
    groups = np.asarray([row["group_id"] for row in val_rows])
    np.savez_compressed(output / "epoch-zero.npz", train=baseline_train, validation=baseline_val,
                        train_replay=replay_train, validation_replay=replay_val,
                        per_lead_train_replay=per_lead_train, per_lead_validation_replay=per_lead_val,
                        train_episode_ids=np.asarray([row["episode_id"] for row in rows if row["split"] == "train"]),
                        episode_ids=ids, groups=groups, labels=val.labels)
    epoch_zero = (_stats(train, baseline_train), _stats(val, baseline_val), baseline_val)

    candidates, run_urls = [], {}
    parameters = sum(p.numel() for p in model.parameters())
    for rate in BODY_RATES:
        torch.manual_seed(SPLIT_SEED)
        model = _initialize(dimension, backbone, probe, device)
        param_groups = [{"params": model.backbone.parameters()}, {"params": model.head.parameters(), "lr": HEAD_RATE}]
        config = {
            **identity, "git_revision": git_revision(), "seed": SPLIT_SEED,
            "parameters": parameters, "lead_frames": lead, "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE, "body_learning_rate": rate, "head_learning_rate": HEAD_RATE,
            "weight_decay": 0.01, "batch": BATCH, "gradient_clip_norm": 1.0,
            "optimizer": "AdamW", "class_balanced_bce": True,
            "selection_metric": "unweighted validation BCE including frozen epoch zero",
            "normalization": "sealed frozen probe FP64 train-only means and scales",
            "frozen_selection_sha256": FROZEN_SELECTION,
            "frozen_probe_sha256": frozen_record["checkpoint_sha256"],
            "provenance": summaries, "device": str(device), "workers": workers,
            "torch": torch.__version__, "numpy": np.__version__,
            "wandb": version("wandb") if mode != "disabled" else None,
        }
        prefix = f"lr{rate:g}"
        with _tracked_run(mode, "train", f"staged-transformer-lead{lead:02d}f-{prefix}", config, output) as run:
            key, state, history, val_logits = _candidate(
                train, val, model, rate, device, workers, run,
                parameter_groups=param_groups, epoch_zero=epoch_zero,
            )
            if run is not None:
                run.summary["selected_epoch"] = key[1]
                run.summary["selected_validation_bce"] = key[0]
                run_urls[prefix] = run.url
        write_json(output / f"{prefix}-curves.json", history)
        np.save(output / f"{prefix}-validation-logits.npy", val_logits, allow_pickle=False)
        candidates.append((key, state, history, val_logits))

    (loss, epoch, rate), state, history, val_logits = min(candidates, key=lambda entry: entry[0])
    validation_logits = val_logits[epoch]
    threshold = validation_threshold(val.labels.astype(np.int8), validation_logits) if epoch else frozen_threshold
    checkpoint = output / "classifier.pt"
    torch.save(state, checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    _, replay = _epoch(model, _batches(val, device, workers), device)
    if not np.array_equal(replay, validation_logits if epoch else per_lead_val):
        raise ValueError("selected checkpoint did not exactly replay the same-device validation logits")
    np.savez_compressed(output / "selected-validation.npz", logits=validation_logits,
                        labels=val.labels, episode_ids=ids, groups=groups)
    record = {
        "git_revision": git_revision(), "cache": identity, "splits": summaries,
        "lead_frames": lead, "dimension": dimension, "parameters": parameters,
        "backbone_parameters": sum(p.numel() for p in model.backbone.parameters()),
        "rate": rate, "head_rate": HEAD_RATE, "epoch": epoch, "validation_bce": loss,
        "threshold_logit": threshold,
        "validation": scores(val.labels.astype(np.int8), validation_logits, threshold),
        "epoch_zero_bce": baseline_bce, "epoch_zero_parity": parity,
        "frozen_probe_sha256": frozen_record["checkpoint_sha256"],
        "frozen_selection_sha256": FROZEN_SELECTION,
        "selected_projection_change_l2": history[epoch]["projection_change_l2"],
        "selected_head_change_l2": history[epoch]["head_change_l2"],
        "final_epoch": history[-1]["epoch"], "final_validation_bce": history[-1]["validation_bce"],
        "selected_train_bce": history[epoch]["train_bce"], "checkpoint_replay_exact": True,
        "wandb_urls": run_urls, "wall_seconds": time.monotonic() - started,
        "files_sha256": {path.name: _sha256(path) for path in sorted(output.iterdir()) if path.is_file()},
    }
    write_json(output / "selection.json", record)
    print(f"lead {lead / FPS:g} s selected epoch {epoch} at {rate:g}: "
          f"validation BCE {baseline_bce:.6f} → {loss:.6f}, replay {parity}", flush=True)


def fit(cache, plan, oracle, frozen, leads, output, mode, device, workers):
    if len(set(leads)) != len(leads):
        raise ValueError("duplicate fitting leads")
    data = _load_role(cache, plan, oracle, "development")
    probe_dir = frozen / "probes"
    selection, arms = _selected_arms(probe_dir, FROZEN_SELECTION, (frozen / "mlp", frozen / "transformer"))
    forecast_file = probe_dir / "development-forecasts.npz"
    if (selection["identity_sha256"] != data[3]["identity_sha256"]
            or _sha256(forecast_file) != selection["development_forecasts_sha256"]):
        raise ValueError("frozen development cache or forecast differs")
    with np.load(forecast_file, allow_pickle=False) as saved:
        if not np.array_equal(saved["episode_ids"], [row["episode_id"] for row in data[0]]):
            raise ValueError("sealed forecast episode order differs")
        forecasts = saved["forecasts"][1]
    backbone = torch.load(frozen / "transformer" / "dynamics.pt", map_location="cpu", weights_only=True)
    replay = _frozen_forecasts(backbone, data[2], data[1], device, workers)
    if not np.array_equal(replay, forecasts):
        raise ValueError(f"episode-major frozen forecast did not replay: max difference "
                         f"{np.max(np.abs(replay - forecasts)):g}")
    for lead in leads:
        _fit_lead(data, forecasts, replay, backbone, arms["transformer-combined", lead], probe_dir,
                  lead, output / f"lead-{lead:02d}", mode, device, workers)


def score(cache, plan, oracle, directory, reviewed_digest, reference, output, mode, device, workers):
    selection_path = directory / "selection.json"
    if _sha256(selection_path) != reviewed_digest:
        raise ValueError("aggregate selection differs from approved digest")
    seal_data = json.loads(selection_path.read_text())
    selections = _selections(directory, seal_data["selections"])
    if (git_revision() != seal_data["git_revision"]
            or any(item["git_revision"] != seal_data["git_revision"]
                   or item["cache"] != seal_data["development_cache"]
                   or item["frozen_selection_sha256"] != FROZEN_SELECTION for item in selections)):
        raise ValueError("scoring source or frozen selection differs from approved digest")
    if _sha256(reference) != DIRECT_PREDICTIONS:
        raise ValueError("reference predictions differ from #75")
    rows, current, windows, identity, summaries = _load_role(cache, plan, oracle, "test")
    if any(seal_data["development_cache"][key] != identity[key] for key in PROFILE_FIELDS):
        raise ValueError("test cache and development cache provenance differ")
    ids = np.asarray([row["episode_id"] for row in rows])
    labels = np.asarray([row["label"] for row in rows], dtype=np.int8)
    groups = np.asarray([row["group_id"] for row in rows])
    with np.load(reference, allow_pickle=False) as saved:
        if not all(np.array_equal(data, saved[key]) for key, data in
                   (("episode_ids", ids), ("labels", labels), ("groups", groups))):
            raise ValueError("test membership differs from #75")
        indexes = [2, 0]  # #75 archive order is direct, current, frozen combined.
        ref_logits, ref_thresholds, ref_curves, draws = (
            saved["logits"][indexes], saved["thresholds"][indexes], saved["curves"][:, indexes],
            saved["draws"],
        )
    by_lead, thresholds, parity = [], [], {}
    frozen_forecasts = None
    for j, (lead, item) in enumerate(zip(LEADS, selections, strict=True)):
        model = StagedTransformer(item["dimension"]).to(device)
        checkpoint = directory / f"lead-{lead:02d}" / "classifier.pt"
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        if item["epoch"]:
            ds = _dataset(rows, current, windows, "test", lead)
            _, logits = _epoch(model, _batches(ds, device, workers), device)
        else:
            if frozen_forecasts is None:
                frozen_forecasts = _frozen_forecasts(model.backbone.state_dict(), windows, current, device, workers)
            features = np.concatenate((current[:, j], frozen_forecasts[:, j]), axis=1).astype(np.float64)
            probe = {
                "mean": model.mean.cpu().numpy(),
                "scale": model.scale.cpu().numpy(),
                "weights": torch.cat((model.head.weight.flatten(), model.head.bias)).detach().cpu().numpy(),
            }
            parity[lead] = _parity(_logits(features, probe), ref_logits[0, j])
            if item["threshold_logit"] != ref_thresholds[0, j]:
                raise ValueError("epoch-zero selection must use the sealed frozen threshold")
            logits = ref_logits[0, j]
        by_lead.append(logits)
        thresholds.append(item["threshold_logit"])
    logits = np.concatenate(([by_lead], ref_logits))
    thresholds = np.concatenate(([thresholds], ref_thresholds))
    absolute, differences, curves = _comparisons(labels, groups, logits, thresholds, draws, NAMES)
    if not np.array_equal(curves[:, 1:], ref_curves, equal_nan=True):
        raise ValueError("reference bootstrap curves failed exact replay")
    output.mkdir()
    predictions = output / "predictions-and-bootstrap.npz"
    np.savez_compressed(predictions, episode_ids=ids, groups=groups, labels=labels,
                        logits=logits, thresholds=thresholds, curves=curves, draws=draws)
    results = {
        "git_revision": git_revision(), "cache": identity, "selection_sha256": reviewed_digest,
        "reference_sha256": DIRECT_PREDICTIONS, "test": summaries["test"], "absolute": absolute,
        "differences": differences, "epoch_zero_test_max_abs_logit_errors": parity,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": DRAW_COUNT,
                      "usable": int(np.isfinite(curves[:, 0, 0, 0]).sum())},
        "predictions_sha256": _sha256(predictions),
    }
    config = {
        **identity, "git_revision": git_revision(), "selection_sha256": reviewed_digest,
        "reference_sha256": DIRECT_PREDICTIONS, "test": summaries["test"],
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": DRAW_COUNT,
    }
    with _tracked_run(mode, "test", "staged-transformer-matched", config, output) as run:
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
        for field in ("cache", "plan", "oracle", "output"):
            command.add_argument(field, type=Path)
        command.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
        command.add_argument("--workers", type=int, default=2)
        command.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
        if name == "fit":
            command.add_argument("--leads", type=int, choices=LEADS, nargs="+", required=True)
            command.add_argument("--frozen", type=Path, required=True)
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
        fit(args.cache, args.plan, args.oracle, args.frozen, args.leads,
            args.output, args.wandb, device, args.workers)
    else:
        score(args.cache, args.plan, args.oracle, args.selection, args.reviewed_digest, args.reference,
              args.output, args.wandb, device, args.workers)


if __name__ == "__main__":
    main()
