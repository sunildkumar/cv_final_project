"""Evaluate frozen physical readouts of true and forecast bottle-stream embeddings."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from .bottle_cache_pilot import states
from .bottle_spatial_probes import decode_regression
from .stream_tune import SEEDS, make_model, predict, save_json
from .stream_tune_data import (
    LABELS_SHA256, POOLED_INDEX_SHA256, _copy_features, _load_features, _verify, load_data,
)
from .video.bottle_oracle_cache import FPS, FUTURE_OFFSET

METHODS = ("mlp", "guided", "transformer", "cvae")
AUDIT_GIT = "c985a2fdf16d04d9517d74b2c2ad97a330626d1c"
PLAN_SHA256 = "7f65a8a6b5df112d098ecb777cd06b5776863d6d54be7465d4fcf64fdc05dc60"
BOOTSTRAP_SEED = 2026
DRAWS = 2000
RIDGE = 0.01
METRICS = (
    "bottle_position_cm", "bottle_rotation_deg", "gripper_position_cm",
    "gripper_opening_mm", "grasp_balanced_accuracy",
)


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def matched_states(plan, cached, labels):
    """Yield receipt-verified current and future states grouped by episode."""
    groups = {}
    for index, episode in enumerate(labels["episode"]):
        groups.setdefault(int(episode), []).append(index)
    for episode, indices in groups.items():
        row = cached[episode]
        episode_id = row["episode_id"]
        source = plan[episode_id]
        keys = ("group_id", "split", "frames_total", "video_sha256")
        if any(source[key] != row[key] for key in keys):
            raise ValueError(f"plan/cache identity mismatch for {episode_id}")
        current = labels["current"][indices] - row["row_start"]
        future = labels["future"][indices] - row["row_start"]
        ends = np.asarray(row["ends"])
        if np.any(current < 0) or np.any(future >= len(ends)) or np.any(future <= current):
            raise ValueError(f"invalid pair indices for {episode_id}")
        frames = np.stack((ends[current], ends[future]))
        if (not np.array_equal(frames[0], labels["end"][indices])
                or not np.array_equal(frames[1], frames[0] + FUTURE_OFFSET)
                or np.any(labels["scene"][indices] != int(row["group_id"].rsplit("-", 1)[1]))
                or np.any(labels["train"][indices] != (row["split"] == "train"))):
            raise ValueError(f"inconsistent matched frame or split for {episode_id}")
        video = Path(source["video_path"])
        directory = video.parent
        receipt = read_json(directory / "receipt.json")
        receipt_keys = ("episode_id", "group_id", "frames_total", "video_sha256")
        if any(receipt[key] != row[key] for key in receipt_keys) or receipt["fps"] != FPS:
            raise ValueError(f"unexpected simulator receipt for {episode_id}")
        path = directory / "observables.npz"
        observed_hash = digest(path)
        if observed_hash != receipt["observables_sha256"]:
            raise ValueError(f"telemetry digest mismatch for {episode_id}")
        with np.load(path, allow_pickle=False) as archive:
            observations = states(archive, frames.ravel(), row["frames_total"])
        yield episode_id, indices, observations, observed_hash


def read_states(plan, cached, labels):
    """Read current and exact +40-frame telemetry in matched label row order."""
    n = len(labels["episode"])
    regression = np.empty((2, n, 16), dtype=np.float32)
    grasped = np.empty((2, n), dtype=bool)
    observable_hashes = {}
    for episode_id, indices, observations, observed_hash in matched_states(plan, cached, labels):
        observable_hashes[episode_id] = observed_hash
        packed = np.column_stack((
            observations["object_pos"], observations["gripper_pos"], observations["gripper_opening"],
            observations["object_rot"].reshape(-1, 9),
        ))
        regression[:, indices] = packed.reshape(2, len(indices), 16)
        grasped[:, indices] = observations["grasped"].reshape(2, len(indices))
    return regression, grasped, observable_hashes


def ridge(features, targets, penalty, weights=None):
    """Solve weighted mean squared loss with an unpenalized intercept."""
    if weights is None:
        weights = features.new_full((len(features),), 1 / len(features))
    weighted = weights[:, None]
    x_mean = (weighted * features).sum(dim=0)
    y_mean = (weighted * targets).sum(dim=0)
    centered = features - x_mean
    gram = centered.T @ (weighted * centered)
    gram.diagonal().add_(penalty)
    coefficient = torch.linalg.solve(gram, centered.T @ (weighted * (targets - y_mean)))
    return coefficient, y_mean - x_mean @ coefficient


def fit_probes(features, regression, grasped):
    """Train one readout per output on true future features using fixed ridge."""
    mean = features.mean(dim=0)
    scale = features.std(dim=0, correction=0)
    scale = torch.where(scale < 1e-6, 1.0, scale)
    x = (features - mean) / scale
    beta, intercept = ridge(x, regression, RIDGE)
    if not grasped.any() or grasped.all():
        raise ValueError("fitting the grasp readout requires both classes")
    weights = torch.where(grasped, 0.5 / grasped.sum(), 0.5 / (~grasped).sum()).to(x.dtype)
    grasp_beta, grasp_intercept = ridge(x, (2 * grasped.to(x.dtype) - 1)[:, None], RIDGE, weights)
    return dict(mean=mean, scale=scale, beta=beta, intercept=intercept,
                grasp_beta=grasp_beta, grasp_intercept=grasp_intercept)


def probe(probes, features):
    x = (features.to(probes["mean"].dtype) - probes["mean"]) / probes["scale"]
    regression = (x @ probes["beta"] + probes["intercept"]).cpu().numpy()
    grasp_score = (x @ probes["grasp_beta"] + probes["grasp_intercept"]).cpu().numpy().ravel()
    if not (np.isfinite(regression).all() and np.isfinite(grasp_score).all()):
        raise ValueError("nonfinite physical probe predictions")
    return regression, grasp_score


def errors(truth, predicted):
    target = decode_regression(truth)
    prediction = decode_regression(predicted)
    cosine = (np.sum(prediction["object_rot"] * target["object_rot"], axis=(-2, -1)) - 1) / 2
    return np.column_stack((
        100 * np.linalg.norm(prediction["object_pos"] - target["object_pos"], axis=1),
        np.rad2deg(np.arccos(np.clip(cosine, -1, 1))),
        100 * np.linalg.norm(prediction["gripper_pos"] - target["gripper_pos"], axis=1),
        1000 * np.abs(prediction["gripper_opening"] - target["gripper_opening"]),
    ))


def summary(values, true_grasp, grasp_score, group_weights):
    """Compute continuous errors and balanced accuracy with window multiplicities."""
    positive = group_weights @ true_grasp
    negative = group_weights @ ~true_grasp
    predicted = grasp_score >= 0
    correctly_positive = group_weights @ (true_grasp & predicted)
    correctly_negative = group_weights @ (~true_grasp & ~predicted)
    with np.errstate(invalid="ignore", divide="ignore"):
        balanced = 0.5 * (correctly_positive / positive + correctly_negative / negative)
    return np.column_stack((group_weights @ values / group_weights.sum(axis=1)[:, None], balanced))


def unpack(values):
    return {metric: float(value) if np.isfinite(value) else None
            for metric, value in zip(METRICS, values, strict=True)}


@torch.no_grad()
def forecasts(audit, raw, grid, row_ids, val, probes, *, readout=probe):
    coverage = {}
    predictions = {}
    x_raw, future_raw = raw["x"][val], raw["future"][val]
    for method in METHODS:
        folder = audit / f"{method}-build"
        config = read_json(folder / "config.json")
        if (config["git"], config["method"], config["labels"], config["pooled"], config["horizon"]) != (
                AUDIT_GIT, method, LABELS_SHA256, POOLED_INDEX_SHA256, FUTURE_OFFSET):
            raise ValueError(f"incompatible fit audit for {method}")
        norm_path = folder / "norm.pt"
        norm = torch.load(norm_path, map_location=x_raw.device, weights_only=True)
        mean, scale = norm["mean"], norm["scale"]
        grid_values = (grid - norm["grid_mean"]) / norm["grid_scale"] if method == "transformer" else None
        data = {"x": (x_raw - mean) / scale, "grid": grid_values}
        target = (future_raw - mean) / scale
        rows = torch.ones(len(x_raw), dtype=torch.bool, device=x_raw.device)
        coverage[method] = dict(config=config, norm_sha256=digest(norm_path), seeds={})
        for seed in SEEDS:
            tag = f"s{seed}"
            path = folder / f"{tag}-pred.pt"
            checkpoint = torch.load(path, map_location=x_raw.device, weights_only=True)
            with np.load(folder / f"{tag}.npz", allow_pickle=False) as audit_rows:
                if not np.array_equal(audit_rows["row"], row_ids):
                    raise ValueError(f"audit row order mismatch for {method}/{seed}")
            if checkpoint["cfg"]["seed"] != seed or checkpoint["tag"] != f"{tag}-pred":
                raise ValueError(f"unexpected checkpoint for {method}/{seed}")
            model = make_model(method, checkpoint["cfg"], x_raw.device)
            model.load_state_dict(checkpoint["state"])
            model.eval().requires_grad_(False)
            standardized = predict(model, data, rows)
            mse = (standardized - target).square().mean().item()
            reference = read_json(folder / f"{tag}.json")["forecast"]["mse"]
            if not np.isclose(mse, reference, rtol=1e-5, atol=1e-6):
                raise ValueError(f"forecast MSE replay mismatch for {method}/{seed}: {mse} vs {reference}")
            predictions[f"{method}/{seed}"] = readout(probes, standardized * scale + mean)
            coverage[method]["seeds"][str(seed)] = dict(
                checkpoint=str(path), sha256=digest(path), epoch=checkpoint["epoch"],
                config=checkpoint["cfg"], mse=mse, audit_mse=reference,
            )
    return predictions, coverage


def run(args, tracker, config):
    out = args.out
    device = torch.device(args.device)
    torch.set_float32_matmul_precision("highest")
    raw = load_data(args.pilot, args.pooled, device, spatial=False)
    row_ids = raw["row"].cpu().numpy()
    train = raw["train"].cpu().numpy()
    train_device = raw["train"]
    val_device = ~train_device
    val = ~train
    with np.load(args.pilot / "labels.npz", allow_pickle=False) as source:
        labels = {key: source[key][row_ids] for key in source.files}
    pooled = read_json(args.pooled / "index.json")
    _verify(args.plan, PLAN_SHA256)
    if pooled["plan_sha256"] != PLAN_SHA256:
        raise ValueError("pooled index does not reference the raw plan")
    plan = {row["episode_id"]: row for row in read_json(args.plan)["episodes"]}
    regression, grasped, hashes = read_states(plan, pooled["episodes"], labels)
    print(f"Aligned {len(row_ids)} rows from {len(hashes)} episodes", flush=True)

    # FP64 makes the normal-equation solve stable across the supported devices.
    future_train = raw["future"][train_device].double()
    future_regression = torch.as_tensor(regression[1, train], dtype=torch.float64, device=device)
    future_grasp = torch.as_tensor(grasped[1, train], device=device)
    probes = fit_probes(future_train, future_regression, future_grasp)
    torch.save({name: value.cpu() for name, value in probes.items()}, out / "probes.pt")
    train_pred, train_grasp_score = probe(probes, future_train)
    train_metrics = unpack(summary(errors(regression[1, train], train_pred), grasped[1, train],
                                   train_grasp_score, np.ones((1, train.sum())))[0])
    del future_train

    cells = _load_features(args.pooled, pooled["representations"], "4x4")
    grid = _copy_features(cells, labels["current"][val], device).reshape(val.sum(), 16, 1024)
    predictions, evidence = forecasts(args.audit, raw, grid, row_ids[val], val_device, probes)
    controls = dict(
        true_future=probe(probes, raw["future"][val_device]),
        current=probe(probes, raw["x"][val_device]),
        telemetry_persistence=(regression[0, val], 2 * grasped[0, val].astype(float) - 1),
        train_constant=(np.broadcast_to(regression[1, train].mean(axis=0, dtype=np.float64),
                                        regression[1, val].shape),
                        np.full(val.sum(), 2 * grasped[1, train].mean() - 1)),
    )

    scenes, group = np.unique(labels["scene"][val], return_inverse=True)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    counts = rng.multinomial(len(scenes), np.full(len(scenes), 1 / len(scenes)), size=DRAWS)
    # Prepend the point-estimate row, followed by the paired resamples.
    weights = np.vstack((np.ones(len(scenes)), counts))[:, group]
    scores = {}
    arrays = dict(row=row_ids[val], scene=labels["scene"][val], target=labels["target"][val],
                  frame=labels["end"][val] + FUTURE_OFFSET, episode=labels["episode"][val],
                  true_physical=regression[1, val], true_grasp=grasped[1, val],
                  bootstrap_scene=scenes, bootstrap_scene_counts=counts)
    for name, (estimate, grasp_score) in (controls | predictions).items():
        values = errors(regression[1, val], estimate)
        scores[name] = summary(values, grasped[1, val], grasp_score, weights)
        arrays[f"{name}/physical"] = estimate
        arrays[f"{name}/grasp_score"] = grasp_score

    for method in METHODS:
        scores[method] = np.mean([scores[f"{method}/{seed}"] for seed in SEEDS], axis=0)
    point = {key: unpack(value[0]) for key, value in scores.items()}
    difference = {key: value - scores["current"] for key, value in scores.items() if key != "current"}
    intervals = {}
    for key, values in difference.items():
        intervals[key] = {}
        for metric, samples in zip(METRICS, values[1:].T, strict=True):
            valid = samples[np.isfinite(samples)]
            intervals[key][metric] = dict(
                low=float(np.quantile(valid, .025)) if len(valid) else None,
                high=float(np.quantile(valid, .975)) if len(valid) else None,
                valid_draws=len(valid),
            )

    coverage = {name: dict(windows=int(mask.sum()), scenes=np.unique(labels["scene"][mask]).size,
                           episodes=np.unique(labels["episode"][mask]).size,
                           grasp_positive=int(grasped[1, mask].sum()))
                for name, mask in (("training", train), ("validation", val))}
    tracker.log({f"train/true_future/{key}": value for key, value in train_metrics.items() if value is not None}
                | {f"validation/{arm}/{key}": value for arm, metrics in point.items()
                   for key, value in metrics.items() if value is not None})
    np.savez_compressed(out / "validation.npz", **arrays)
    save_json(out / "observables.json", hashes)
    save_json(out / "results.json", dict(
        config=config, coverage=coverage, wandb_url=tracker.url, checkpoints=evidence, training=train_metrics,
        validation=point, differences_vs_current={key: unpack(value[0]) for key, value in difference.items()},
        difference_ci95=intervals,
    ))
    print(json.dumps({"coverage": coverage, "validation": point}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "pooled", "plan", "audit", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda:0"))
    parser.add_argument("--wandb-mode", default="online", choices=("online", "offline"))
    args = parser.parse_args()
    import wandb

    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    config = dict(
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        predictor_git=AUDIT_GIT, labels=LABELS_SHA256, pooled=POOLED_INDEX_SHA256, plan=PLAN_SHA256,
        device=args.device, torch=str(torch.__version__), numpy=np.__version__,
        inputs={name: str(getattr(args, name).resolve()) for name in ("pilot", "pooled", "plan", "audit")},
        selection="fixed ridge, no validation tuning", ridge=RIDGE, forecast_seeds=SEEDS,
        precision="float64 probe solve, float32 forecasts", horizon_frames=FUTURE_OFFSET, fps=FPS,
        bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=DRAWS,
    )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    with wandb.init(entity="cv-final-project", project="libero-forecasting", mode=args.wandb_mode,
                    dir=str(args.out), config=config, name=f"probe-ridge-bottle-h2-physical-{timestamp}") as tracker:
        print(tracker.url, flush=True)
        run(args, tracker, config)


if __name__ == "__main__":
    main()
