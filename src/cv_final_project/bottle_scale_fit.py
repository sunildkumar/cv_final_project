"""Fit or seal the deterministic bottle study with development caches only."""

import argparse
from dataclasses import replace
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import Dataset

from .bottle_direct import DirectTransformer, _candidate, _epoch
from .bottle_dynamics import (
    BATCH, FAMILIES, LEARNING_RATES, Windows, _batches, _epoch as dynamics_epoch,
    _membership, _predict, build_model,
)
from .bottle_dynamics_probe import ARMS as FORECAST_ARMS, _arm_features, _fit_arm
from .bottle_dynamics_probe import ORACLE_PAYLOAD_SHA256, ORACLE_PLAN_SHA256, ORACLE_SELECTION_SHA256
from .bottle_finetune import BODY_RATES, FROZEN_SELECTION, HEAD_RATE, _initialize, _logits, _stats
from .bottle_oracle import ARMS as CONTROL_ARMS, _tracked_run, arm_features, scores, validation_threshold
from .bottle_scale_data import load_index, verified_json
from .video.bottle_oracle_cache import LEADS, SPLIT_SEED, _sha256, git_revision, load_cache, write_json

MIN_EPOCHS = 12
MAX_EPOCHS = 48
PATIENCE = 8
MSE_IMPROVEMENT = .001
LINEAR_STEPS = 300
ARMS = (*CONTROL_ARMS, *FORECAST_ARMS)
ORIGINAL_DIGESTS = {
    "oracle": ORACLE_SELECTION_SHA256,
    "probes": FROZEN_SELECTION,
    "direct": "66d09b1c6aaef04f2f2e8162a20cd25d4981634a060e419a62b5cf733532202e",
    "staged": "0160e4c4a59d2e8cab5abfbf3a8e15d5d563589f7eead8b2776d5ea4d10f15d9",
    "mlp": "7f5287e29fe4fae76c2b6686548b6c5c9cdd1736f2c5b6bb7ebe51d290298eaf",
    "transformer": "b41c104df96dd960765dd917987e20c22ed5f7a7a4a9f11635bca12b56ec38c8",
}


def original_pools(anchors, oracle):
    """Use the exact #73 development anchor pool when the original encode exists."""
    plan = oracle / "plan.json"
    if _sha256(plan) != ORACLE_PLAN_SHA256:
        raise ValueError("original oracle plan digest differs")
    rows, pooled, info = load_cache(plan, oracle / "development" / "cache", "development")
    if info["payload_sha256"] != ORACLE_PAYLOAD_SHA256["development"]:
        raise ValueError("original anchor feature payload differs")
    lookup = {episode: i for i, episode in enumerate(anchors.episode_ids)}
    positions = [lookup[row["episode_id"]] for row in rows]
    if any(any(row[key] != anchors.rows[pos][key] for key in ("split", "group_id", "label"))
           for pos, row in zip(positions, rows, strict=True)):
        raise ValueError("original anchor assignment differs")
    current, future = anchors.current.copy(), anchors.future.copy()
    drift = {
        "attempts": len(positions),
        "max_abs_native_current": float(np.max(np.abs(current[positions] - pooled[:, 0]))),
        "max_abs_native_future": float(np.max(np.abs(future[positions] - pooled[:, 1]))),
    }
    if max(drift["max_abs_native_current"], drift["max_abs_native_future"]) > 2e-5:
        raise ValueError("original independent pooled encodes do not agree")
    current[positions], future[positions] = pooled[:, 0], pooled[:, 1]
    return replace(anchors, current=current, future=future), drift


def common_config(cache, device, workers, mode):
    return {
        "cache_index_sha256": cache.identity["index_sha256"],
        "data_overlay_sha256": cache.identity.get("data_overlay_sha256"),
        "data_overlay_episodes": cache.identity.get("data_overlay_episodes", 0),
        "git_revision": git_revision(), "seed": SPLIT_SEED,
        "device": str(device), "workers": workers, "torch": torch.__version__,
        "numpy": np.__version__, "wandb": version("wandb") if mode != "disabled" else None,
        "scene_counts": {split: len(groups) for split, groups in cache.scene_ids.items()},
    }


def fit_dynamics(cache, family, output, args):
    train, val = (cache.dense(split, tokens=family == "transformer") for split in ("train", "validation"))
    device = torch.device(args.device)
    dimension = train[0][1].shape[-1]
    config = {
        **common_config(cache, device, args.workers, args.wandb), "family": family,
        "train_pairs": len(train), "validation_pairs": len(val), "dimension": dimension,
        "min_epochs": MIN_EPOCHS, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
        "relative_improvement": MSE_IMPROVEMENT, "learning_rates": LEARNING_RATES,
        "batch": BATCH, "optimizer": "AdamW, decay .01, gradient clip 1.0",
        "autocast": "BF16 on CUDA",
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, dataset in (("train", train), ("validation", val)):
        path = output / f"{name}-membership.json"
        write_json(path, _membership(dataset.windows))
        config[f"{name}_membership_sha256"] = _sha256(path)
    validation_batches = _batches(val, device, args.workers)
    history, best, links = {}, (float("inf"), 0, 0), {}
    checkpoint = output / "dynamics.pt"
    started = time.monotonic()
    for rate in LEARNING_RATES:
        torch.manual_seed(SPLIT_SEED)
        model = build_model(family, dimension).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
        rows = history[rate] = []
        reference, reference_epoch = float("inf"), 0
        with _tracked_run(args.wandb, "train", f"scale5-{family}-lr{rate:g}",
                          dict(config, learning_rate=rate), output) as run:
            for epoch in range(MAX_EPOCHS + 1):
                train_batches = _batches(train, device, args.workers, SPLIT_SEED + epoch if epoch else None)
                training = dynamics_epoch(model, train_batches, device, optimizer if epoch else None)
                validation = dynamics_epoch(model, validation_batches, device)
                mse = validation["mse"]
                if epoch == 0 and mse != validation["persistence_mse"]:
                    raise ValueError("initialized forecast differs from identity")
                if mse < reference * (1 - MSE_IMPROVEMENT):
                    reference, reference_epoch = mse, epoch
                if (mse, epoch, rate) < best:
                    best = (mse, epoch, rate)
                    torch.save(model.state_dict(), checkpoint)
                row = {"epoch": epoch, "updates": epoch * len(train_batches),
                       "train": training, "validation": validation}
                rows.append(row)
                if run is not None:
                    run.log({"updates": row["updates"], **{
                        f"{split}_{key}": value for split in ("train", "validation")
                        for key, value in row[split].items()
                    }}, step=epoch)
                print(json.dumps({"rate": rate, **row}), flush=True)
                if epoch >= MIN_EPOCHS and epoch - reference_epoch >= PATIENCE:
                    break
            if not any(row["train"]["gradient_norm"] > 0 for row in rows):
                raise ValueError("dynamics optimizer never received a nonzero gradient")
            if run is not None:
                links[str(rate)] = run.url
                run.summary["min_validation_mse"] = min(r["validation"]["mse"] for r in rows)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    replay = dynamics_epoch(model, validation_batches, device)
    if not np.isclose(replay["mse"], best[0], rtol=1e-6, atol=1e-10):
        raise ValueError("selected dynamics checkpoint failed validation replay")
    sensitivity = {}
    for limit in (12, 36):
        mse, epoch, rate = min((r["validation"]["mse"], r["epoch"], rate)
                               for rate, rows in history.items() for r in rows if r["epoch"] <= limit)
        sensitivity[str(limit)] = {"mse": mse, "epoch": epoch, "rate": rate}
    write_json(output / "curves.json", history)
    write_json(output / "selection.json", {
        **config, "checkpoint_sha256": _sha256(checkpoint), "selected_epoch": best[1],
        "selected_lr": best[2], "validation": replay, "validation_budget_sensitivity": sensitivity,
        "parameters": sum(p.numel() for p in model.parameters()), "wandb_urls": links,
        "curves_sha256": _sha256(output / "curves.json"), "wall_seconds": time.monotonic() - started,
    })


def forecast(family, directory, anchors, device, workers, selection_sha):
    record = verified_json(directory / "selection.json", selection_sha)
    checkpoint = directory / "dynamics.pt"
    if record["family"] != family or _sha256(checkpoint) != record["checkpoint_sha256"]:
        raise ValueError("frozen dynamics family or state differs")
    model = build_model(family, record["dimension"]).to(device).eval().requires_grad_(False)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    batches = _batches(Windows(anchors.windows, family == "transformer"), device, workers)
    with torch.inference_mode():
        predictions = [_predict(model, inputs, current, device).cpu().numpy()
                       for inputs, current, _ in batches]
    array = np.concatenate(predictions).reshape(anchors.current.shape)
    if not np.isfinite(array).all():
        raise ValueError("nonfinite frozen dynamics prediction")
    return array


def load_linear(directory, record):
    filename = record["checkpoint"]
    if filename != Path(filename).name or _sha256(directory / filename) != record["checkpoint_sha256"]:
        raise ValueError("frozen linear checkpoint digest differs")
    with np.load(directory / filename, allow_pickle=False) as arrays:
        return dict(arrays)


def fit_probes(cache, anchors, output, args, drift):
    device = torch.device(args.device)
    output.mkdir(parents=True, exist_ok=False)
    config = common_config(cache, device, args.workers, args.wandb)
    predictions, digests = {}, {}
    for family in FAMILIES:
        directory = output.parent / family
        sha = _sha256(directory / "selection.json")
        if verified_json(directory / "selection.json", sha)["cache_index_sha256"] != args.index_sha:
            raise ValueError("dynamics fit used a different development cache index")
        predictions[family] = forecast(family, directory, anchors, device, args.workers, sha)
        digests[family] = sha
    labels, train = anchors.labels, anchors.mask("train")
    summary = anchors.summary()
    pooled = np.stack((anchors.current, anchors.future), axis=1)
    arms = []
    for arm in ARMS:
        for j, lead in enumerate(LEADS):
            x = (arm_features(pooled, arm, j) if arm in CONTROL_ARMS else
                 _arm_features(anchors.current, predictions[arm.split("-")[0]], arm, j))
            record = _fit_arm(x, labels, train, ~train, arm, lead, output, args.wandb,
                              dict(config, splits=summary, dynamics_selection_sha256=digests),
                              updates=LINEAR_STEPS, run_prefix="scale5-")
            curves = output / f"{arm}-lead{lead:02d}f-curves.json"
            minimum = min((r["validation_bce"], -float(l2), step)
                          for l2, rows in json.loads(curves.read_text()).items()
                          for step, r in enumerate(rows[:151]))
            arms.append(dict(record, curves_sha256=_sha256(curves), through_step_150={
                "validation_bce": minimum[0], "l2": -minimum[1], "step": minimum[2],
            }))
    path = output / "development-forecasts.npz"
    np.savez_compressed(path, episode_ids=anchors.episode_ids, **predictions)
    write_json(output / "selection.json", {
        **config, "arms": arms, "dynamics_selection_sha256": digests, "splits": summary,
        "original_pool_replay": drift, "forecasts_sha256": _sha256(path),
    })


class ResidentClips(Dataset):
    """Keep a single lead's exact token and pool inputs resident during fitting."""

    def __init__(self, source):
        self.labels = source.labels
        first = source[0]
        self.arrays = tuple(np.empty((len(source), *value.shape), dtype=value.dtype) for value in first)
        for index in range(len(source)):
            for array, value in zip(self.arrays, first if index == 0 else source[index], strict=True):
                array[index] = value

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return tuple(array[index] for array in self.arrays)


def fit_classifier(cache, anchors, kind, output, args):
    device = torch.device(args.device)
    dimension = anchors.current.shape[-1]
    config = common_config(cache, device, args.workers, args.wandb)
    output.mkdir(parents=True, exist_ok=True)
    staged = kind == "staged"
    if staged:
        probe_dir = output.parent / "probes"
        probe_sha = _sha256(probe_dir / "selection.json")
        probe_record = verified_json(probe_dir / "selection.json", probe_sha)
        if probe_record["cache_index_sha256"] != args.index_sha:
            raise ValueError("staged initialization used a different development cache")
        forecast_file = probe_dir / "development-forecasts.npz"
        if _sha256(forecast_file) != probe_record["forecasts_sha256"]:
            raise ValueError("development forecasts differ")
        with np.load(forecast_file, allow_pickle=False) as saved:
            if not np.array_equal(saved["episode_ids"], anchors.episode_ids):
                raise ValueError("development forecast order differs")
            predictions = saved["transformer"]
        transformer = output.parent / "transformer"
        transformer_sha = probe_record["dynamics_selection_sha256"]["transformer"]
        replay = forecast("transformer", transformer, anchors, device, args.workers, transformer_sha)
        if not np.array_equal(replay, predictions):
            raise ValueError("staged forecast does not exactly replay episode-major predictions")
        backbone = torch.load(transformer / "dynamics.pt", map_location="cpu", weights_only=True)
        config.update(frozen_probe_selection_sha256=probe_sha, transformer_selection_sha256=transformer_sha)

    for lead in args.leads:
        j = LEADS.index(lead)
        train, val = (anchors.dataset(split, lead) for split in ("train", "validation"))
        directory = output / f"lead-{lead:02d}"
        directory.mkdir()
        candidates, links = [], {}
        rates = BODY_RATES if staged else LEARNING_RATES
        config.update(lead_frames=lead, min_epochs=MIN_EPOCHS, max_epochs=MAX_EPOCHS, patience=PATIENCE,
                      batch=BATCH, optimizer="AdamW, decay .01, gradient clip 1.0",
                      class_balanced=True, splits=anchors.summary())
        if staged:
            record = next(row for row in probe_record["arms"]
                          if row["arm"] == "transformer-combined" and row["lead_frames"] == lead)
            state = load_linear(probe_dir, record)
            features = _arm_features(anchors.current, predictions, "transformer-combined", j)
            baseline_train, baseline_val = (_logits(features[anchors.mask(split)], state)
                                            for split in ("train", "validation"))
            epoch_zero = _stats(train, baseline_train), _stats(val, baseline_val), baseline_val
            if abs(epoch_zero[1]["bce"] - record["validation_bce"]) > 1e-12:
                raise ValueError("staged epoch-zero BCE differs from matching frozen probe")
        else:
            mean, scale = train.scale()
            epoch_zero = None
        started = time.monotonic()
        if args.resident_clips:
            train, val = ResidentClips(train), ResidentClips(val)
        config["resident_clips"] = args.resident_clips
        for rate in rates:
            torch.manual_seed(SPLIT_SEED)
            if staged:
                model = _initialize(dimension, backbone, state, device)
                groups = [{"params": model.backbone.parameters()},
                          {"params": model.head.parameters(), "lr": HEAD_RATE}]
                _, per_lead_zero = _epoch(model, _batches(val, device, args.workers), device)
                config["epoch_zero_per_lead_max_abs"] = float(np.max(np.abs(per_lead_zero - baseline_val)))
            else:
                model = DirectTransformer(dimension).to(device)
                model.mean.copy_(torch.as_tensor(mean, device=device))
                model.scale.copy_(torch.as_tensor(scale, device=device))
                groups = None
            prefix = f"lr{rate:g}"
            with _tracked_run(args.wandb, "train", f"scale5-{kind}-lead{lead:02d}f-{prefix}", {
                **config, "learning_rate": rate, "head_rate": HEAD_RATE if staged else rate,
                "parameters": sum(p.numel() for p in model.parameters()),
            }, directory) as run:
                candidate = _candidate(
                    train, val, model, rate, device, args.workers, run,
                    parameter_groups=groups, epoch_zero=epoch_zero,
                    min_epochs=MIN_EPOCHS, max_epochs=MAX_EPOCHS, patience=PATIENCE,
                )
                if run is not None:
                    run.summary["selected_epoch"] = candidate[0][1]
                    run.summary["selected_validation_bce"] = candidate[0][0]
                    links[prefix] = run.url
            write_json(directory / f"{prefix}-curves.json", candidate[2])
            np.save(directory / f"{prefix}-validation-logits.npy", candidate[3], allow_pickle=False)
            candidates.append(candidate)
        (loss, epoch, rate), weights, history, logits = min(candidates, key=lambda x: x[0])
        threshold = (record["threshold_logit"] if staged and not epoch else
                     validation_threshold(val.labels.astype(np.int8), logits[epoch]))
        checkpoint = directory / "classifier.pt"
        torch.save(weights, checkpoint)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        _, replay = _epoch(model, _batches(val, device, args.workers), device)
        if not np.array_equal(replay, per_lead_zero if staged and not epoch else logits[epoch]):
            raise ValueError("selected classifier checkpoint failed validation replay")
        np.savez_compressed(directory / "selected-validation.npz", logits=logits[epoch],
                            labels=val.labels, episode_ids=anchors.episode_ids[anchors.mask("validation")])
        sensitivity = min((row["validation_bce"], row["epoch"], candidate[0][2])
                          for candidate in candidates for row in candidate[2][:21])
        write_json(directory / "selection.json", {
            **config, "kind": kind, "dimension": dimension, "rate": rate, "epoch": epoch,
            "validation_bce": loss, "threshold_logit": threshold, "checkpoint_replay_exact": True,
            "validation": scores(val.labels.astype(np.int8), logits[epoch], threshold),
            "final_epoch": history[-1]["epoch"], "wandb_urls": links,
            "parameters": sum(p.numel() for p in model.parameters()),
            "wall_seconds": time.monotonic() - started,
            "through_epoch_20": dict(zip(("validation_bce", "epoch", "rate"), sensitivity, strict=True)),
            "files_sha256": {f.name: _sha256(f) for f in directory.iterdir() if f.is_file()},
        })


def _artifact(directory, selection_sha):
    return {"path": str(directory.resolve()), "sha256": selection_sha}


def _classifier_artifacts(directory, digests):
    if set(digests) != {f"lead-{lead:02d}" for lead in LEADS}:
        raise ValueError("classifier seal does not cover the five leads")
    result = {}
    for lead in LEADS:
        key = f"lead-{lead:02d}"
        child = directory / key
        sha = digests[key]
        record = verified_json(child / "selection.json", sha)
        files = record["files_sha256"]
        if record["lead_frames"] != lead or "classifier.pt" not in files or any(
            Path(file).name != file or _sha256(child / file) != digest
            for file, digest in files.items()
        ):
            raise ValueError(f"classifier artifacts do not match lead seal: {child}")
        result[str(lead)] = _artifact(child, sha)
    return result


def _linear_artifact(directory, sha, expected_arms):
    record = verified_json(directory / "selection.json", sha)
    arms = {(item["arm"], item["lead_frames"]): item for item in record["arms"]}
    if len(arms) != len(record["arms"]) or set(arms) != {
        (arm, lead) for arm in expected_arms for lead in LEADS
    }:
        raise ValueError("linear checkpoint coverage differs")
    for item in arms.values():
        load_linear(directory, item)
        if "curves_sha256" in item:
            path = directory / f"{item['arm']}-lead{item['lead_frames']:02d}f-curves.json"
            if _sha256(path) != item["curves_sha256"]:
                raise ValueError("linear curves digest differs")
    return _artifact(directory, sha), record


def freeze(cache, args):
    root = args.fit_root
    scale = len(cache.scene_ids["train"])
    oracle, _ = _linear_artifact(args.oracle / "fitted-retry1", ORIGINAL_DIGESTS["oracle"], CONTROL_ARMS)
    if scale == 140:
        linear, linear_record = _linear_artifact(root / "probes", ORIGINAL_DIGESTS["probes"], FORECAST_ARMS)
        classifier_roots = {"direct": args.original_direct, "staged": args.original_staged}
    else:
        path = root / "probes" / "selection.json"
        linear, linear_record = _linear_artifact(path.parent, _sha256(path), ARMS)
        if linear_record["cache_index_sha256"] != args.index_sha:
            raise ValueError("probe cache index differs")
        classifier_roots = {kind: root / kind for kind in ("direct", "staged")}
    dynamics = {}
    for family, sha in linear_record["dynamics_selection_sha256"].items():
        if scale == 140 and sha != ORIGINAL_DIGESTS[family]:
            raise ValueError("historical dynamics selection differs")
        directory = root / family
        record = verified_json(directory / "selection.json", sha)
        if _sha256(directory / "dynamics.pt") != record["checkpoint_sha256"]:
            raise ValueError("dynamics checkpoint digest differs")
        if scale == 700 and (
            record["cache_index_sha256"] != args.index_sha
            or _sha256(directory / "curves.json") != record["curves_sha256"]
            or any(_sha256(directory / f"{split}-membership.json") != record[f"{split}_membership_sha256"]
                   for split in ("train", "validation"))
        ):
            raise ValueError("dynamics evidence differs from fit selection")
        dynamics[family] = _artifact(directory, sha)
    if set(dynamics) != set(FAMILIES):
        raise ValueError("dynamics selection is incomplete")
    classifiers = {}
    for kind, directory in classifier_roots.items():
        if scale == 140:
            digests = verified_json(directory / "selection.json", ORIGINAL_DIGESTS[kind])["selections"]
        else:
            digests = {f"lead-{lead:02d}": _sha256(directory / f"lead-{lead:02d}" / "selection.json")
                       for lead in LEADS}
        classifiers[kind] = _classifier_artifacts(directory, digests)
        if scale == 700:
            for item in classifiers[kind].values():
                record = verified_json(Path(item["path"]) / "selection.json", item["sha256"])
                if record["cache_index_sha256"] != args.index_sha or record["kind"] != kind:
                    raise ValueError("classifier fit has a different cache or variant")
                if kind == "staged" and (
                    record["frozen_probe_selection_sha256"] != linear["sha256"]
                    or record["transformer_selection_sha256"] != dynamics["transformer"]["sha256"]
                ):
                    raise ValueError("staged fit uses a different forecast or linear probe")
    write_json(args.output, {
        "train_scenes": scale, "development_index_sha256": args.index_sha,
        "git_revision": git_revision(), "oracle": oracle, "linear": linear,
        "dynamics": dynamics, "classifiers": classifiers,
    })
    print(_sha256(args.output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("dynamics", "probes", "direct", "staged", "freeze"):
        sub = subs.add_parser(name)
        sub.add_argument("index", type=Path)
        sub.add_argument("index_sha")
        sub.add_argument("output", type=Path)
        if name != "dynamics":
            sub.add_argument("--oracle", type=Path, required=True, help="original #73 run root")
        if name == "freeze":
            sub.add_argument("--fit-root", type=Path, required=True)
            sub.add_argument("--original-direct", type=Path)
            sub.add_argument("--original-staged", type=Path)
        else:
            sub.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
            sub.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
            sub.add_argument("--workers", type=int, default=4)
        if name == "dynamics":
            sub.add_argument("--family", choices=FAMILIES, required=True)
        if name in ("direct", "staged"):
            sub.add_argument("--leads", type=int, nargs="+", choices=LEADS, default=LEADS)
            sub.add_argument("--resident-clips", action="store_true")
    args = parser.parse_args()
    cache = load_index(args.index, "development", args.index_sha)
    if args.command == "freeze":
        if len(cache.scene_ids["train"]) == 140 and not (args.original_direct and args.original_staged):
            parser.error("original classifier directories are required for the 140-scene seal")
        freeze(cache, args)
        return
    if len(cache.scene_ids["train"]) != 700:
        parser.error("new deterministic fitting requires 700 training scenes")
    if args.command == "dynamics":
        fit_dynamics(cache, args.family, args.output, args)
    else:
        anchors, drift = original_pools(cache.anchors(), args.oracle)
        if args.command == "probes":
            fit_probes(cache, anchors, args.output, args, drift)
        else:
            if len(set(args.leads)) != len(args.leads):
                parser.error("duplicate classifier lead")
            fit_classifier(cache, anchors, args.command, args.output, args)


if __name__ == "__main__":
    main()
