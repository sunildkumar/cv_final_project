"""Read continuous bottle embeddings from episode-sized memory-mapped arrays."""

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

from .bottle_stream import ClipKey, _scene_splits
from .video.bottle_oracle_cache import FRAMES, FUTURE_OFFSET
from .video.folder_cache import _sha256

STRIDE_FRAMES = 10
TIME, SIDE, WIDTH = 8, 16, 1024
TOKEN_SHAPE = (TIME * SIDE * SIDE, WIDTH)
SPLITS = ("train", "validation", "test")
DEFAULT_POOLING = "4x4"
POOLING_GRIDS = {"global": 1, "2x2": 2, "4x4": 4, "8x8": 8, "16x16": 16}


def _pooling_grid(pooling):
    if isinstance(pooling, str):
        if pooling == "full":
            return None
        if pooling in POOLING_GRIDS:
            return POOLING_GRIDS[pooling]
    raise ValueError(f"unknown token pooling: {pooling}")


def pool_tokens(tokens: np.ndarray, pooling: str = DEFAULT_POOLING) -> np.ndarray:
    """Return cell-major FP32 features or the full FP16 token array.

    Tokens are ordered by time, row, then column. A grid cell averages its
    contiguous spatial region across every time slice.
    """
    grid = _pooling_grid(pooling)
    if tokens.shape != TOKEN_SHAPE or tokens.dtype != np.float16:
        raise ValueError(f"expected FP16 tokens with shape {TOKEN_SHAPE}")
    if not np.isfinite(tokens).all():
        raise ValueError("nonfinite raw tokens")
    if grid is None:
        return tokens
    cell = SIDE // grid
    spatial = tokens.reshape(TIME, grid, cell, grid, cell, WIDTH)
    return spatial.mean(axis=(0, 2, 4), dtype=np.float32).reshape(-1)


def _string(record, key):
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"expected nonempty {key}")
    return value


def _digest(record, key):
    value = _string(record, key)
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"invalid SHA-256 for {key}")
    return value


@dataclass(frozen=True, slots=True)
class RawTokenEpisode:
    episode_id: str
    group_id: str
    split: str
    frames_total: int
    ends: range
    video_sha256: str
    path: Path
    sha256: str


@dataclass(frozen=True, slots=True)
class RawTokenPair:
    episode: RawTokenEpisode
    current_end: int
    future_end: int
    current: np.ndarray
    future: np.ndarray


class RawTokenCache:
    """Validate a published index, then map token arrays on demand."""

    def __init__(self, index_path, *, verify_digests=False, expected_plan_sha256=None):
        index_path = Path(index_path).resolve()
        index = json.loads(index_path.read_text())
        if (not isinstance(index, dict) or type(index.get("schema_version")) is not int
                or index["schema_version"] != 1):
            raise ValueError("unsupported raw token cache schema")
        self.plan_sha256 = _digest(index, "plan_sha256")
        if expected_plan_sha256 is not None and self.plan_sha256 != expected_plan_sha256:
            raise ValueError("raw token cache plan digest mismatch")
        rows = index.get("episodes")
        if not isinstance(rows, list) or not rows:
            raise ValueError("expected nonempty raw token cache episodes")

        self._episodes = {}
        self._mapped = None
        groups, videos, paths = {}, {}, set()
        for row in rows:
            episode = self._read_episode(row, index_path.parent)
            if episode.episode_id in self._episodes:
                raise ValueError(f"duplicate cache episode: {episode.episode_id}")
            if groups.setdefault(episode.group_id, episode.split) != episode.split:
                raise ValueError(f"cache scene crosses splits: {episode.group_id}")
            if videos.setdefault(episode.video_sha256, episode.split) != episode.split:
                raise ValueError(f"cache video crosses splits: {episode.episode_id}")
            if episode.path in paths:
                raise ValueError(f"duplicate cache token path: {episode.path}")
            paths.add(episode.path)
            self._episodes[episode.episode_id] = episode

        if verify_digests:
            for episode in self._episodes.values():
                if _sha256(episode.path) != episode.sha256:
                    raise ValueError(f"raw token digest mismatch: {episode.episode_id}")

    @staticmethod
    def _read_episode(row, root):
        if not isinstance(row, dict):
            raise ValueError("expected raw token episode record")
        episode_id = _string(row, "episode_id")
        group = _string(row, "group_id")
        split = _string(row, "split")
        if split not in SPLITS:
            raise ValueError(f"unknown split: {split}")
        frames_total = row.get("frames_total")
        if type(frames_total) is not int or frames_total < FRAMES:
            raise ValueError(f"invalid footage length: {episode_id}")
        ends = range(FRAMES - 1, frames_total, STRIDE_FRAMES)
        raw_ends = row.get("ends")
        if (not isinstance(raw_ends, list)
                or len(raw_ends) != (frames_total - FRAMES) // STRIDE_FRAMES + 1
                or any(type(got) is not int or got != want for got, want in zip(raw_ends, ends))):
            raise ValueError(f"invalid continuous clip ends: {episode_id}")
        relative = Path(_string(row, "path"))
        path = (root / relative).resolve()
        if (relative.is_absolute() or ".." in relative.parts
                or path.suffix != ".npy" or not path.is_relative_to(root)):
            raise ValueError(f"invalid raw token path: {relative}")
        return RawTokenEpisode(
            episode_id, group, split, frames_total, ends, _digest(row, "video_sha256"),
            path, _digest(row, "sha256"),
        )

    @property
    def episodes(self) -> tuple[RawTokenEpisode, ...]:
        return tuple(self._episodes.values())

    def _array(self, episode):
        mapped = self._mapped
        if mapped is not None and mapped[0] == episode.episode_id:
            return mapped[1]
        array = np.lib.format.open_memmap(episode.path, mode="r")
        if (array.shape != (len(episode.ends), *TOKEN_SHAPE) or array.dtype != np.float16
                or not array.flags.c_contiguous
                or episode.path.stat().st_size != array.offset + array.nbytes):
            raise ValueError(f"invalid raw token array for episode: {episode.episode_id}")
        self._mapped = (episode.episode_id, array)
        return array

    def tokens(self, episode_id: str, end: int) -> np.ndarray:
        """Get the read-only FP16 view for an exact frame endpoint."""
        episode = self._episodes[episode_id]
        if type(end) is not int or end not in episode.ends:
            raise KeyError((episode_id, end))
        index = (end - episode.ends.start) // STRIDE_FRAMES
        return self._array(episode)[index]

    def matched_clips(self, episodes, scene_ids, *, pooling=DEFAULT_POOLING):
        """Adapt to bottle_stream's clip mapping after verifying source identities."""
        _pooling_grid(pooling)
        reviewed = {}
        for episode in episodes:
            if episode.episode_id in reviewed:
                raise ValueError(f"duplicate trajectory: {episode.episode_id}")
            reviewed[episode.episode_id] = episode
        membership = _scene_splits(scene_ids)
        for cached in self._episodes.values():
            source = reviewed.get(cached.episode_id)
            if (source is None or cached.video_sha256 != source.video_sha256
                    or cached.group_id != source.scene_id or cached.frames_total != source.frames_total
                    or cached.split != membership.get(source.scene_id)):
                raise ValueError(f"cache episode and reviewed footage differ: {cached.episode_id}")
        return _RawClips(self, pooling)

    def iter_pairs(
        self, horizon_frames: int = FUTURE_OFFSET, *, split=None, pooling=DEFAULT_POOLING,
    ):
        """Yield exact pairs in ascending endpoint order within each episode."""
        if (type(horizon_frames) is not int or horizon_frames <= 0
                or horizon_frames % STRIDE_FRAMES):
            raise ValueError(f"horizon must be a positive multiple of {STRIDE_FRAMES} frames")
        if split is not None and split not in SPLITS:
            raise ValueError(f"unknown split: {split}")
        _pooling_grid(pooling)
        for episode in self._episodes.values():
            if split is not None and episode.split != split:
                continue
            for end in range(episode.ends.start, episode.frames_total - horizon_frames, STRIDE_FRAMES):
                future = end + horizon_frames
                yield RawTokenPair(
                    episode, end, future,
                    pool_tokens(self.tokens(episode.episode_id, end), pooling),
                    pool_tokens(self.tokens(episode.episode_id, future), pooling),
                )


class _RawClips(Mapping[ClipKey, np.ndarray]):
    def __init__(self, cache, pooling):
        self._cache = cache
        self._pooling = pooling

    def __contains__(self, key):
        if not isinstance(key, tuple) or len(key) != 3:
            return False
        episode_id, start, end = key
        if not isinstance(episode_id, str) or type(start) is not int or type(end) is not int:
            return False
        episode = self._cache._episodes.get(episode_id)
        return episode is not None and start == end - FRAMES + 1 and end in episode.ends

    def __getitem__(self, key):
        if key not in self:
            raise KeyError(key)
        episode_id, _, end = key
        return pool_tokens(self._cache.tokens(episode_id, end), self._pooling)

    def __iter__(self):
        for episode in self._cache.episodes:
            for end in episode.ends:
                yield (episode.episode_id, end - FRAMES + 1, end)

    def __len__(self):
        return sum(len(episode.ends) for episode in self._cache.episodes)
