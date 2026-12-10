"""Read a reviewed compound cache for the fixed bottle scaling study."""

from dataclasses import dataclass
import json
import os
from pathlib import Path

import numpy as np

from .bottle_direct import _dataset
from .bottle_dynamics import Windows, _windows, load_role
from .bottle_oracle import _data_summary
from .bottle_scale_overlay import apply_overlay
from .video.bottle_oracle_cache import LEADS, _sha256, group_splits

OLD_DEVELOPMENT_PLAN = "977583d61305ce9334932d73b6d1419766e3790539f8ae2dfe9cc4ade3717c13"
NEW_TRAIN = {f"goal2-scene-{i:04d}" for i in range(200, 760)}
FRESH_TEST = {f"goal2-scene-{i:04d}" for i in range(760, 910)}


def verified_json(path, digest):
    path = Path(path)
    if _sha256(path) != digest:
        raise ValueError(f"reviewed digest differs: {path}")
    return json.loads(path.read_text())


@dataclass(frozen=True)
class Anchors:
    rows: list
    windows: list
    current: np.ndarray
    future: np.ndarray

    @property
    def labels(self):
        return np.asarray([row["label"] for row in self.rows], dtype=np.int8)

    @property
    def episode_ids(self):
        return np.asarray([row["episode_id"] for row in self.rows])

    @property
    def groups(self):
        return np.asarray([row["group_id"] for row in self.rows])

    def mask(self, split):
        return np.asarray([row["split"] == split for row in self.rows])

    def dataset(self, split, lead):
        return _dataset(self.rows, self.current, self.windows, split, lead)

    def summary(self):
        return {split: _data_summary([r for r in self.rows if r["split"] == split])
                for split in sorted({r["split"] for r in self.rows})}


@dataclass(frozen=True)
class ScaleCache:
    episodes: list
    identity: dict
    scene_ids: dict

    def dense(self, split, tokens):
        if self.identity["role"] != "development" or split not in self.scene_ids:
            raise ValueError("dense windows require an explicit development split")
        return Windows(_windows(self.episodes, split, "dense_indices"), tokens)

    def anchors(self):
        rows, windows, current, future = [], [], [], []
        for episode in self.episodes:
            row = episode.row
            indices = row["evaluation_indices"]
            if not indices:
                continue
            if (len(indices) != len(LEADS) or len(set(indices)) != len(LEADS)
                    or "release_frame" in row and
                    [row["current_ends"][i] for i in indices] !=
                    [row["release_frame"] - lead for lead in LEADS]):
                raise ValueError(f"incorrect anchor lead coverage: {row['episode_id']}")
            rows.append({k: row[k] for k in ("episode_id", "group_id", "split", "label")})
            windows.extend((episode, index) for index in indices)
            current.append(episode.array("current")[indices])
            future.append(episode.array("future")[indices])
        if not rows:
            raise ValueError("no eligible release-aligned attempts")
        current, future = (np.ascontiguousarray(np.stack(xs), dtype=np.float32)
                           for xs in (current, future))
        if current.ndim != 3 or future.shape != current.shape or not all(
            np.isfinite(xs).all() for xs in (current, future)
        ):
            raise ValueError("invalid pooled anchor features")
        return Anchors(rows, windows, current, future)


def _registered_scenes(scene_ids, role):
    groups = {split: set(ids) for split, ids in scene_ids.items()}
    if (any(len(groups[split]) != len(ids) for split, ids in scene_ids.items())
            or len(set().union(*groups.values())) != sum(map(len, groups.values()))):
        raise ValueError("duplicate or overlapping registered scenes")
    if role == "test":
        if groups != {"test": FRESH_TEST}:
            raise ValueError("assessment requires exactly the 150 new scene IDs")
        return
    if role != "development" or set(groups) != {"train", "validation"}:
        raise ValueError("unknown cache role or incorrect named splits")
    train, validation = groups["train"], groups["validation"]
    if (len(train) not in (140, 700) or len(validation) != 30
            or train & FRESH_TEST or any(not s.startswith("goal2-scene-")
                or not s.removeprefix("goal2-scene-").isdigit() for s in train | validation)):
        raise ValueError("incorrect development scene register")
    initial = set(scene_ids["train"][:140])
    old = {f"goal2-scene-{i:04d}" for i in range(200)}
    original = group_splits(old)
    if (initial != {s for s in old if original[s] == "train"}
            or validation != {s for s in old if original[s] == "validation"}
            or len(train) == 700 and train - initial != NEW_TRAIN):
        raise ValueError("development register does not contain the nested original train split")


def load_index(path, expected_role, expected_sha256):
    """Validate compound manifests, preserving an episode-major canonical order."""
    path = Path(path).resolve()
    index = verified_json(path, expected_sha256)
    if index["role"] != expected_role or not index["parts"]:
        raise ValueError("cache index role or part list differs")
    scenes = index["scene_ids"]
    _registered_scenes(scenes, expected_role)
    episodes, identities, seen_episodes, seen_groups = [], [], set(), set()
    allowed = {split: set(groups) for split, groups in scenes.items()}
    for i, part in enumerate(index["parts"]):
        directory = (path.parent / part["path"]).resolve()
        plan = directory / "plan.json"
        plan_sha = _sha256(plan)
        if plan_sha != part["plan_sha256"]:
            raise ValueError(f"cache plan digest differs: {plan}")
        if expected_role == "development" and (i == 0) != (plan_sha == OLD_DEVELOPMENT_PLAN):
            raise ValueError("development cache must begin with the exact original development part")
        loaded, identity = load_role(directory, plan, expected_role)
        if identity["shards_sha256"] != part["shards_sha256"]:
            raise ValueError(f"cache manifest digests differ: {directory}")
        if identities and any(identity[k] != identities[0][k] for k in ("encoder", "encoder_revision")):
            raise ValueError("encoder changed inside a compound cache")
        part_groups = set()
        for episode in loaded:
            row = episode.row
            episode_id, group = row["episode_id"], row["group_id"]
            if (episode_id in seen_episodes or group in seen_groups or group not in allowed[row["split"]]
                    or expected_role == "development" and (i == 0) != (group not in NEW_TRAIN)):
                raise ValueError(f"cache membership crosses roles or parts: {episode_id}")
            seen_episodes.add(episode_id)
            part_groups.add(group)
        seen_groups.update(part_groups)
        episodes.extend(loaded)
        identities.append(identity)
    episodes.sort(key=lambda ep: ep.row["episode_id"])
    identity = {"role": expected_role, "index_sha256": expected_sha256, "parts": identities,
                "encoder": identities[0]["encoder"], "encoder_revision": identities[0]["encoder_revision"]}
    overlay = os.environ.get("BOTTLE_SCALE_OVERLAY")
    overlay_sha = os.environ.get("BOTTLE_SCALE_OVERLAY_SHA256")
    if overlay or overlay_sha:
        if expected_role != "development" or not overlay or not overlay_sha:
            raise ValueError("a development staging manifest and its SHA-256 must be supplied together")
        episodes = apply_overlay(episodes, expected_sha256, overlay, overlay_sha)
        identity["data_overlay_sha256"] = overlay_sha
        identity["data_overlay_episodes"] = sum(ep.overlay_directory is not None for ep in episodes)
    return ScaleCache(episodes, identity, scenes)


def check_matched(small, large, test=None):
    """Check exact nested development membership and the unseen assessment boundary."""
    if (small.scene_ids["train"] != large.scene_ids["train"][:140]
            or len(small.scene_ids["train"]) != 140 or len(large.scene_ids["train"]) != 700
            or small.scene_ids["validation"] != large.scene_ids["validation"]
            or small.identity["parts"] != large.identity["parts"][:1]):
        raise ValueError("development caches do not preserve the exact nested original split")
    if test is not None:
        if any(test.identity[key] != large.identity[key] for key in ("encoder", "encoder_revision")):
            raise ValueError("assessment encoder differs from development")
        development_clips = {clip for ep in large.episodes for clip in ep.row["clip_sha256"]}
        if any(clip in development_clips for ep in test.episodes for clip in ep.row["clip_sha256"]):
            raise ValueError("exact decoded clip repeats across the development/assessment boundary")
