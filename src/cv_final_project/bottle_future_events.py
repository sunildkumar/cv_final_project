"""Probe future tipping and cabinet support on frozen bottle embedding forecasts."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from .bottle_horizon_summary import _interval
from .bottle_physical import (
    AUDIT_GIT, BOOTSTRAP_SEED, DRAWS, METHODS, PLAN_SHA256, RIDGE, SEEDS,
    forecasts, matched_states, read_json, ridge,
)
from .stream_tune import save_json
from .stream_tune_data import (
    LABELS_SHA256, POOLED_INDEX_SHA256, _copy_features, _load_features, _verify, load_data,
)
from .video.bottle_oracle_cache import FPS, FUTURE_OFFSET

TARGETS = ("tipped", "supported")
CONTROLS = ("current", "true_future", "telemetry_persistence", "train_majority")
METRICS = ("balanced_accuracy", "recall", "precision", "specificity")
SCORE_ARMS = (*CONTROLS, *(f"{method}/{seed}" for method in METHODS for seed in SEEDS))


def read_events(plan, cached, labels):
    truth = np.empty((2, len(labels["episode"]), len(TARGETS)), dtype=bool)
    hashes = {}
    for episode_id, indices, observations, sha256 in matched_states(plan, cached, labels):
        truth[:, indices] = np.column_stack([observations[key] for key in TARGETS]).reshape(
            2, len(indices), len(TARGETS)
        )
        hashes[episode_id] = sha256
    return truth, hashes


def fit_probes(future, truth):
    """Fit class-weighted linear readouts on the training future split."""
    features = future.double()
    mean = features.mean(dim=0)
    scale = features.std(dim=0, correction=0)
    scale = torch.where(scale < 1e-6, 1.0, scale)
    standardized = (features - mean) / scale
    coefficients, intercepts = [], []
    for target, positive in zip(TARGETS, truth.T, strict=True):
        mask = torch.as_tensor(positive, device=features.device)
        n_positive = int(mask.sum())
        if not 0 < n_positive < len(mask):
            raise ValueError(f"both training classes are required for {target}")
        weights = torch.full((len(mask),), 0.5 / (len(mask) - n_positive), dtype=features.dtype)
        weights[mask] = 0.5 / n_positive
        coefficient, intercept = ridge(standardized, (2 * mask.double() - 1)[:, None], RIDGE, weights)
        coefficients.append(coefficient)
        intercepts.append(intercept)
    return {
        "mean": mean, "scale": scale,
        "coefficient": torch.cat(coefficients, dim=1), "intercept": torch.cat(intercepts),
    }


@torch.no_grad()
def event_scores(probes, features):
    values = ((features.double() - probes["mean"]) / probes["scale"]) @ probes["coefficient"] + probes["intercept"]
    if not torch.isfinite(values).all():
        raise ValueError("nonfinite event readout scores")
    return values.numpy()


def scene_confusion(truth, scores, groups, scenes):
    if truth.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("expected finite matched event scores")
    predicted = scores >= 0
    # Columns are TN, FP, FN, TP.
    counts = np.empty((scenes, len(TARGETS), 4), dtype=np.int64)
    for target in range(len(TARGETS)):
        pairs = groups * 4 + 2 * truth[:, target] + predicted[:, target]
        counts[:, target] = np.bincount(pairs, minlength=scenes * 4).reshape(scenes, 4)
    return counts


def metrics(confusion):
    tn, fp, fn, tp = np.moveaxis(confusion, -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = tp / (tp + fn)
        precision = tp / (tp + fp)
        specificity = tn / (tn + fp)
    return np.stack(((recall + specificity) / 2, recall, precision, specificity), axis=-1)


def _as_dict(value):
    return {
        target: {metric: float(item) if np.isfinite(item) else None for metric, item in zip(METRICS, values, strict=True)}
        for target, values in zip(TARGETS, value, strict=True)
    }


def summarize_validation(arrays):
    truth = arrays["future_truth"]
    scenes, groups = np.unique(arrays["scene"], return_inverse=True)
    counts = arrays["bootstrap_scene_counts"]
    if not np.array_equal(scenes, arrays["bootstrap_scene"]) or counts.shape != (DRAWS, len(scenes)):
        raise ValueError("unexpected scene-bootstrap membership")
    weights = np.vstack((np.ones(len(scenes), dtype=np.int64), counts))
    confusion = {
        arm: scene_confusion(truth, arrays[f"{arm}/score"], groups, len(scenes)) for arm in SCORE_ARMS
    }
    outcomes = {
        arm: metrics(np.einsum("bs,stc->btc", weights, values))
        for arm, values in confusion.items()
    }
    for method in METHODS:
        outcomes[method] = np.mean([outcomes[f"{method}/{seed}"] for seed in SEEDS], axis=0)
    scores = {arm: _as_dict(values[0]) for arm, values in outcomes.items()}
    delta = {arm: values - outcomes["current"] for arm, values in outcomes.items() if arm != "current"}
    return {
        "scores": scores,
        "confusion": {arm: dict(zip(TARGETS, values.sum(0).tolist(), strict=True)) for arm, values in confusion.items()},
        "delta_vs_current": {arm: _as_dict(values[0]) for arm, values in delta.items()},
        "interval_vs_current": {
            arm: {
                target: {metric: _interval(values[1:, i, k]) for k, metric in enumerate(METRICS[:2])}
                for i, target in enumerate(TARGETS)
            }
            for arm, values in delta.items()
        },
    }


def describe_support(truth, labels, selected):
    return {
        key: {
            "positive_windows": int(positive.sum()),
            "negative_windows": int(selected.sum() - positive.sum()),
            "positive_episodes": int(np.unique(labels["episode"][positive]).size),
            "positive_scenes": int(np.unique(labels["scene"][positive]).size),
        }
        for key, positive in zip(TARGETS, (truth & selected[:, None]).T, strict=True)
    }


def run(args, tracker, config):
    device = torch.device("cpu")
    torch.set_float32_matmul_precision("highest")
    raw = load_data(args.pilot, args.pooled, device, spatial=False)
    row_ids, train = raw["row"].numpy(), raw["train"].numpy()
    validation = ~train
    with np.load(args.pilot / "labels.npz", allow_pickle=False) as payload:
        labels = {key: payload[key][row_ids] for key in payload.files}
    pooled = read_json(args.pooled / "index.json")
    _verify(args.plan, PLAN_SHA256)
    if pooled["plan_sha256"] != PLAN_SHA256:
        raise ValueError("pooled index does not reference the raw plan")
    metadata = {
        "row": row_ids[validation], "scene": labels["scene"][validation],
        "episode": labels["episode"][validation], "target": labels["target"][validation],
        "frame": labels["end"][validation] + FUTURE_OFFSET,
    }
    with np.load(args.physical_validation, allow_pickle=False) as reference:
        for key, value in metadata.items():
            np.testing.assert_array_equal(value, reference[key])
    plan = {row["episode_id"]: row for row in read_json(args.plan)["episodes"]}
    truth, hashes = read_events(plan, pooled["episodes"], labels)
    print(f"Aligned {len(row_ids)} rows from {len(hashes)} episodes", flush=True)

    future_train = raw["future"][raw["train"]]
    probes = fit_probes(future_train, truth[1, train])
    torch.save(probes, args.out / "probes.pt")
    train_outcomes = event_scores(probes, future_train)
    train_confusion = scene_confusion(truth[1, train], train_outcomes, np.zeros(train.sum(), dtype=int), 1)
    training = _as_dict(metrics(train_confusion[0]))
    del future_train
    cells = _load_features(args.pooled, pooled["representations"], "4x4")
    grid = _copy_features(cells, labels["current"][validation], device).reshape(validation.sum(), 16, 1024)
    predictions, evidence = forecasts(
        args.audit, raw, grid, metadata["row"], ~raw["train"], probes, readout=event_scores,
    )
    val = ~raw["train"]
    predictions.update(
        current=event_scores(probes, raw["x"][val]), true_future=event_scores(probes, raw["future"][val]),
        telemetry_persistence=2 * truth[0, validation].astype(float) - 1,
        train_majority=np.broadcast_to(2 * truth[1, train].mean(axis=0) - 1, truth[1, validation].shape),
    )
    scenes = np.unique(metadata["scene"])
    counts = np.random.default_rng(BOOTSTRAP_SEED).multinomial(
        len(scenes), np.full(len(scenes), 1 / len(scenes)), size=DRAWS,
    )
    arrays = {
        **metadata, "current_truth": truth[0, validation], "future_truth": truth[1, validation],
        "bootstrap_scene": scenes, "bootstrap_scene_counts": counts,
        **{f"{arm}/score": values for arm, values in predictions.items()},
    }
    summary = summarize_validation(arrays)
    for arm, outcomes in {"true_future_train": training, **summary["scores"]}.items():
        tracker.log({
            f"{arm}/{target}/{metric}": value for target, row in outcomes.items()
            for metric, value in row.items() if value is not None
        })
    np.savez_compressed(args.out / "validation.npz", **arrays)
    save_json(args.out / "observables.json", hashes)
    coverage = {
        "train": describe_support(truth[1], labels, train),
        "validation": describe_support(truth[1], labels, validation),
    }
    save_json(args.out / "results.json", dict(
        **summary, config=config, support=coverage, train_scores=training,
        wandb_url=tracker.url, checkpoints=evidence,
    ))
    print(json.dumps({"support": coverage, "scores": summary["scores"]}), flush=True)


def main():
    if sys.argv[1:2] == ["replay"]:
        parser = argparse.ArgumentParser(description="Replay validation metrics from the saved score archive.")
        parser.add_argument("out", type=Path)
        args = parser.parse_args(sys.argv[2:])
        with np.load(args.out / "validation.npz", allow_pickle=False) as archive:
            replay = summarize_validation(archive)
        logged = read_json(args.out / "results.json")
        if any(logged[key] != value for key, value in replay.items()):
            raise ValueError("saved validation metrics differ from replay")
        print(json.dumps(replay, indent=2, allow_nan=False))
        return

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "pooled", "plan", "audit", "physical_validation", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if torch.get_num_threads() > 3:
        parser.error("set OMP_NUM_THREADS and MKL_NUM_THREADS to at most 3")
    import wandb

    args.out.mkdir(parents=True)
    config = dict(
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        predictor_git=AUDIT_GIT, labels=LABELS_SHA256, pooled=POOLED_INDEX_SHA256, plan=PLAN_SHA256,
        inputs={name: str(getattr(args, name).resolve()) for name in ("pilot", "pooled", "plan", "audit", "physical_validation")},
        device="cpu", threads=torch.get_num_threads(), torch=str(torch.__version__), numpy=np.__version__,
        ridge=RIDGE, threshold=0, horizon_frames=FUTURE_OFFSET, fps=FPS, forecast_seeds=SEEDS,
        bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=DRAWS, selection="fixed training-only probe",
    )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    with wandb.init(entity="cv-final-project", project="libero-forecasting", dir=str(args.out.resolve()),
                    name=f"probe-ridge-bottle-future-events-h40-{timestamp}", config=config) as tracker:
        print(tracker.url, flush=True)
        run(args, tracker, config)


if __name__ == "__main__":
    main()
