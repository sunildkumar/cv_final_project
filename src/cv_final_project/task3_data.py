"""Trajectory-wise Task 3 caches. A batch row always starts at a fresh reset."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .libero_protocol import stable_hash, window_targets
from .video.collection import digest
from .video.data import WindowConfig

CLIP = 16
OFFSETS = (1, 2, 3)
TIMEOUT_CUTOFFS = (15, 63, 111, 159, 191)
TIMEOUT_STEPS = (TIMEOUT_CUTOFFS[-1] + 1) // CLIP
WINDOW = WindowConfig(frames_per_clip=CLIP, context_clips=1, window_stride=CLIP,
                      future_offsets_seconds=tuple(i * CLIP / 20 for i in OFFSETS))


def inventory(manifest, *, train_only=False):
    manifest = Path(manifest)
    rows = []
    scenes, videos, episodes, paths = {}, {}, set(), set()
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        if row["split"] == "validation":
            row["split"] = "val"
        split = row["split"]
        scene, episode = row["scene_id"], row["episode_id"]
        if type(scene) not in (int, str) or not str(scene).strip() or not isinstance(episode, str) or not episode:
            raise ValueError("expected nonempty scene and episode IDs")
        if split not in ("train", "val", "test") or scenes.setdefault(str(scene), split) != split:
            raise ValueError(f"invalid or overlapping split for scene {scene}")
        video = row.get("video_sha256")
        if video and videos.setdefault(video, split) != split:
            raise ValueError("duplicate video across splits")
        path = (manifest.parent / row["path"]).resolve()
        if episode in episodes or path in paths:
            raise ValueError(f"duplicate episode or cache path for {episode}")
        episodes.add(episode)
        paths.add(path)
        if row.get("task_id", 3) != 3 or row["fps"] != 20 or row["frames"] < CLIP:
            raise ValueError(f"invalid Task 3 timing for {episode}")
        row.setdefault("ever_success", row["first_success_frame"] is not None)
        rows.append(dict(row, path=path))
    expected = {"train"} if train_only else {"train", "val", "test"}
    if set(scenes.values()) != expected:
        raise ValueError(f"expected splits {sorted(expected)}")
    return rows


def timeout_targets(row):
    """Assign the eventual outcome to early complete clips ending before termination."""
    event = row["first_success_frame"]
    frames = row["frames"]
    if type(frames) is not int or row["ever_success"] != (event is not None):
        raise ValueError("inconsistent Task 3 outcome")
    if event is None and frames != 521:
        raise ValueError("missing success is a timeout only at the audited 520-step cap")
    if event is not None and (type(event) is not int or event != frames - 1):
        raise ValueError("expected first success at the terminal frame")
    cutoffs = torch.arange(CLIP - 1, frames, CLIP)
    valid = (cutoffs < frames - 1) & (cutoffs <= TIMEOUT_CUTOFFS[-1])
    labels = torch.full_like(cutoffs, int(event is None))
    return torch.stack((labels, valid), dim=1).float()


def load_split(rows, split, target="completion"):
    if target == "monitor":
        from .task3_monitor import balance, monitor_targets
    if target not in ("completion", "timeout", "monitor"):
        raise ValueError("unknown forecasting target")
    sequences, hashes = [], {}
    for row in rows:
        if row["split"] != split:
            continue
        path = row["path"]
        hashes[row["episode_id"]] = digest(path)
        if row.get("sha256", hashes[row["episode_id"]]) != hashes[row["episode_id"]]:
            raise ValueError(f"cache checksum mismatch for {path}")
        with np.load(path, allow_pickle=False) as cache:
            x = cache["embeddings"]
        if target == "monitor":
            targets = monitor_targets(row)
            if not targets[:, 1].any():
                raise ValueError("forecast horizon leaves no eligible clip in an episode")
        elif target == "timeout":
            targets = timeout_targets(row)
        else:
            targets = torch.tensor([w["target"] for w in window_targets(row, WINDOW)])
        if row.get("frame_source") == "reset":
            if target != "monitor" or x.shape != (1, 1024):
                raise ValueError("expected exactly one reset embedding for monitoring")
            x = np.repeat(x, len(targets), axis=0)
        if (x.shape != (len(targets), 1024) or x.dtype.kind != "f"
                or not np.isfinite(x).all()):
            raise ValueError(f"invalid embeddings in {path}")
        sequences.append(dict(episode=row["episode_id"], x=torch.from_numpy(x.astype(np.float32)),
                              y=targets[:, 0], valid=targets[:, 1].bool(),
                              active=torch.arange(15, row["frames"], 16) < row["frames"] - 1))
    if target == "monitor":
        balance(sequences)
    return sequences, stable_hash(hashes)


def collate(sequences):
    keys = ["x", "y", "valid"]
    if "weights" in sequences[0]:
        keys.append("weights")
    batch = {key: pad_sequence([s[key] for s in sequences], batch_first=True)
             for key in keys}
    batch["episode"] = [s["episode"] for s in sequences]
    batch["length"] = torch.tensor([len(s["x"]) for s in sequences])
    return batch


def clock_scores(train, sequences):
    """Laplace-smoothed probability by elapsed clip, fitted on eligible train labels."""
    batch = collate(train)
    width = max(len(s["x"]) for s in sequences)
    positive = (batch["valid"] * batch["y"]).sum(0)
    total = batch["valid"].sum(0)
    scores = torch.full((width,), 0.5)
    n = min(width, len(total))
    scores[:n] = (positive[:n] + 1) / (total[:n] + 2)
    return torch.cat([scores[:len(s["x"])][s["valid"]] for s in sequences]).numpy()
