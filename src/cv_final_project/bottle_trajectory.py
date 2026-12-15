"""Replay the frozen fit-audit MLP for one validation trajectory and project it."""

import argparse
from pathlib import Path
import subprocess

import numpy as np
import torch

from .bottle_physical import AUDIT_GIT, PLAN_SHA256, digest, read_json
from .bottle_stream import Target
from .bottle_stream_labels import _episode_map, _first_terminal, build_labels
from .stream_tune import make_model, predict, save_json
from .stream_tune_data import LABELS_SHA256, POOLED_INDEX_SHA256, load_data
from .video.bottle_oracle_cache import FPS, FUTURE_OFFSET

SEED = 2026
MIN_WINDOWS = 10


def select_episode(pooled, events, labels, validation_rows):
    annotations = _episode_map(events)
    episodes = pooled["episodes"]
    counts = np.bincount(labels["episode"][validation_rows], minlength=len(episodes))
    eligible = []
    for index, episode in enumerate(episodes):
        if episode["split"] != "validation" or counts[index] < MIN_WINDOWS:
            continue
        event, _ = _first_terminal(annotations[episode["episode_id"]])
        if event and event.target == Target.FAIL:
            eligible.append((episode["group_id"], episode["episode_id"], index, event))
    _, _, index, event = min(eligible)
    selected = labels["episode"][validation_rows] == index
    return episodes[index], event, selected, len(eligible)


def replay_mlp(folder, data, device):
    config = read_json(folder / "config.json")
    expected = dict(git=AUDIT_GIT, method="mlp", labels=LABELS_SHA256,
                    pooled=POOLED_INDEX_SHA256, horizon=FUTURE_OFFSET)
    if any(config[key] != value for key, value in expected.items()):
        raise ValueError("incompatible fit-audit configuration")
    val = ~data["train"]
    rows = data["row"][val].numpy()
    tag = f"s{SEED}"
    with np.load(folder / f"{tag}.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["row"], rows):
            raise ValueError("fit-audit validation row order mismatch")
    norm_path = folder / "norm.pt"
    norm = torch.load(norm_path, map_location=device, weights_only=True)
    mean, scale = norm["mean"], norm["scale"]
    path = folder / f"{tag}-pred.pt"
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint["cfg"]["seed"] != SEED or checkpoint["tag"] != f"{tag}-pred":
        raise ValueError("unexpected MLP checkpoint")
    model = make_model("mlp", checkpoint["cfg"], device)
    model.load_state_dict(checkpoint["state"])
    x = (data["x"][val] - mean) / scale
    target = (data["future"][val] - mean) / scale
    standardized = predict(model, {"x": x, "grid": None}, torch.ones(len(x), dtype=torch.bool))
    mse = (standardized - target).square().mean().item()
    reference = read_json(folder / f"{tag}.json")["forecast"]["mse"]
    if not np.isclose(mse, reference, rtol=1e-5, atol=1e-6):
        raise ValueError(f"MLP replay mismatch: {mse} vs {reference}")
    coverage = dict(source=config["git"], seed=SEED, config=checkpoint["cfg"],
                    epoch=checkpoint["epoch"], checkpoint_sha256=digest(path),
                    norm_sha256=digest(norm_path), validation_mse=mse,
                    audit_validation_mse=reference, validation_windows=len(x))
    return (standardized * scale + mean).numpy(), coverage


def fit_pca(train):
    centered = train.double().numpy()
    center = centered.mean(axis=0)
    centered -= center
    scatter = centered.T @ centered
    values, vectors = np.linalg.eigh(scatter)
    components = vectors[:, -1:-3:-1].copy()
    # Orient each axis by its largest-magnitude loading.
    anchors = np.argmax(np.abs(components), axis=0)
    components *= np.sign(components[anchors, np.arange(2)])
    explained = values[-1:-3:-1] / values.sum()
    return center, components, explained


def run(args):
    device = torch.device("cpu")
    torch.set_float32_matmul_precision("highest")
    data = load_data(args.pilot, args.pooled, device, spatial=False)
    pooled = read_json(args.pooled / "index.json")
    events = read_json(args.events)
    if pooled["plan_sha256"] != PLAN_SHA256:
        raise ValueError("unexpected source plan")
    labels, _ = build_labels(events, pooled, horizon_frames=FUTURE_OFFSET)
    with np.load(args.pilot / "labels.npz", allow_pickle=False) as released:
        if any(not np.array_equal(values, released[name]) for name, values in labels.items()):
            raise ValueError("regenerated labels differ from the fit audit")
    validation_rows = data["row"][~data["train"]].numpy()
    episode, event, selected, eligible = select_episode(pooled, events, labels, validation_rows)
    rows = validation_rows[selected]
    rows_order = np.argsort(labels["end"][rows], kind="stable")
    rows = rows[rows_order]
    ends = np.asarray(episode["ends"])
    current = labels["current"][rows] - episode["row_start"]
    future = labels["future"][rows] - episode["row_start"]
    origins = labels["end"][rows]
    if (np.any(current < 0) or np.any(future >= len(ends))
            or not np.array_equal(ends[current], origins)
            or not np.array_equal(ends[future], origins + FUTURE_OFFSET)
            or np.any(np.diff(origins) <= 0)
            or int(episode["group_id"].rsplit("-", 1)[1]) != labels["scene"][rows[0]]):
        raise ValueError("selected pairs do not match exact validation clip endpoints")
    features = np.load(args.pooled / pooled["representations"]["global"]["path"],
                       mmap_mode="r", allow_pickle=False)
    observed = features[episode["row_start"]:episode["row_stop"]]
    if len(observed) != len(ends) or not np.isfinite(observed).all():
        raise ValueError("invalid observed episode cache")
    predicted, replay = replay_mlp(args.audit / "mlp-build", data, device)
    center, components, explained = fit_pca(data["x"][data["train"]])
    actual = (observed - center) @ components
    forecast = (predicted[selected][rows_order] - center) @ components

    args.out.mkdir(parents=True, exist_ok=False)
    np.savez(args.out / "pca.npz", center=center, components=components)
    save_json(args.out / "trajectory.json", dict(
        source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        episode=episode["episode_id"], scene=episode["group_id"], split=episode["split"],
        outcome=event.subtype, outcome_frame=event.frame, fps=FPS, horizon_frames=FUTURE_OFFSET,
        video_sha256=episode["video_sha256"], plan_sha256=PLAN_SHA256,
        global_sha256=pooled["representations"]["global"]["sha256"],
        events_sha256=digest(args.events), eligible_episodes=eligible,
        matched_rows=rows.tolist(), frame_origins=origins.tolist(), frame_targets=ends[future].tolist(),
        frame_actual=ends.tolist(), actual=actual.tolist(), predicted=forecast.tolist(),
        explained_variance_ratio=explained.tolist(), training_windows=int(data["train"].sum()),
        training_scenes=int(data["scene"][data["train"]].unique().numel()), replay=replay,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "pooled", "events", "audit", "out"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
