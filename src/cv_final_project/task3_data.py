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
WINDOW = WindowConfig(frames_per_clip=CLIP, context_clips=1, window_stride=CLIP,
                      future_offsets_seconds=tuple(i * CLIP / 20 for i in OFFSETS))


def inventory(manifest):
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
    if set(scenes.values()) != {"train", "val", "test"}:
        raise ValueError("expected train, val and test scenes")
    return rows


def load_split(rows, split):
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
        targets = torch.tensor([w["target"] for w in window_targets(row, WINDOW)])
        if (x.shape != (len(targets), 1024) or x.dtype.kind != "f"
                or not np.isfinite(x).all()):
            raise ValueError(f"invalid embeddings in {path}")
        sequences.append(dict(episode=row["episode_id"], x=torch.from_numpy(x.astype(np.float32)),
                              y=targets[:, 0], valid=targets[:, 1].bool()))
    return sequences, stable_hash(hashes)


def collate(sequences):
    batch = {key: pad_sequence([s[key] for s in sequences], batch_first=True)
             for key in ("x", "y", "valid")}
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
