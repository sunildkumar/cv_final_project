"""PyTorch loading of saved LIBERO/LeRobot video-window embeddings.

Consumes existing video.encoder.cache_features outputs directly. No video
files, simulator, encoder weights, network, or GPU are needed at training time.
"""

from pathlib import Path

import numpy as np

from .embedding_data import (
    CachedEmbeddingDataset, cache_paths, checked_shapes, embedding_loaders,
    integer, payload_path, read_json, text,
)
from .video.data import WindowConfig, read_manifest


def _window_config(value):
    if not isinstance(value, dict):
        raise ValueError("cache needs its resolved window_config")
    value = dict(value)
    for name in ("future_offsets_seconds", "resize"):
        if value.get(name) is not None:
            value[name] = tuple(value[name])
    try:
        return WindowConfig(**value)
    except TypeError as exc:
        raise ValueError(f"invalid cached window config: {exc}") from exc


def _timing(episode, config, start):
    if start % config.window_stride or start + config.observed_span >= len(episode.timestamps):
        raise ValueError("cached window start is outside the episode or off its window stride")
    with np.errstate(over="ignore", invalid="ignore"):
        offsets = np.array(config.future_offsets_seconds) * episode.fps
    limit = np.iinfo(np.int64).max - len(episode.timestamps) - config.observed_span
    if (not np.isfinite(offsets).all() or np.any(np.rint(offsets) < 1) or np.any(offsets >= limit)
            or not np.allclose(offsets, np.rint(offsets), rtol=0, atol=1e-6)):
        raise ValueError("cached future offsets must align to positive representable episode frame offsets")
    observed = (start + np.arange(config.context_clips)[:, None] * config.context_stride
                + np.arange(config.frames_per_clip)[None, :] * config.frame_stride)
    cutoff = int(observed[-1, -1])
    future = (cutoff + np.rint(offsets).astype(int)[:, None]
              + np.arange(config.frames_per_clip)[None, :] * config.frame_stride)
    valid = future[:, -1] < len(episode.timestamps)
    times = np.asarray(episode.timestamps)
    future_times = np.full(future.shape, np.nan)
    future_times[valid] = times[future[valid]]
    return cutoff, times[observed], future_times, valid


class LiberoEmbeddingDataset(CachedEmbeddingDataset):
    """Match saved window embeddings to the exact original episode manifest.

    Each item has observed_embeddings [S,D], future_embeddings [K,D], bool
    future_mask [K], and metadata. Optional external targets are returned as
    `target`, never inferred from task names/success. All tensors stay on CPU.
    """

    def __init__(self, source_manifest, cache_manifests, *, split,
                 split_manifest=None, target_manifest=None, require_future=False, payload_hashes=None):
        _, source_digest = read_json(source_manifest)
        try:
            episodes, dataset_source = read_manifest(source_manifest)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"invalid episode source manifest: {exc}") from exc
        by_id = {episode.episode_id: episode for episode in episodes}
        rows, profiles, digests = [], [], []
        for path in cache_paths(cache_manifests):
            report, digest = read_json(path)
            digests.append(digest)
            if report.get("manifest_sha256") != source_digest or report.get("dataset_source") != dataset_source:
                raise ValueError("LIBERO cache does not match the exact source manifest/provenance")
            config = _window_config(report.get("window_config"))
            original_split = text(report.get("split"), "cached split")
            windows = report.get("windows")
            if not isinstance(windows, list) or not windows:
                raise ValueError("expected LIBERO windows cache; use CachedEmbeddingDataset for folder records")
            if integer(report.get("cached_windows"), "cached_windows", 1) != len(windows):
                raise ValueError("cached_windows does not match the manifest inventory")
            available = sum(max(0, (len(e.timestamps) - config.observed_span - 1) // config.window_stride + 1)
                            for e in episodes if e.split == original_split)
            if report.get("available_windows") != available or len(windows) > available:
                raise ValueError("available_windows differs from source window geometry")
            profiles.append({k: report.get(k) for k in ("model_id", "model_revision", "pooling", "window_config")})
            for window in windows:
                episode_id = text(window.get("episode_id"), "episode_id")
                episode = by_id.get(episode_id)
                if episode is None or episode.split != original_split:
                    raise ValueError("cache episode/split is absent from the original source inventory")
                start = integer(window.get("window_start_frame"), "window_start_frame")
                cutoff, observed_times, future_times, mask = _timing(episode, config, start)
                shape = checked_shapes(window.get("observed_shape"), "observed_shape", 2)
                if shape[0] != config.context_clips:
                    raise ValueError("cached history length differs from window_config")
                if integer(window.get("valid_future_targets"), "valid_future_targets") != int(mask.sum()):
                    raise ValueError("cached valid target count differs from source episode timing")
                sample_id = f"{episode_id}/window-{start:08d}"
                metadata = {
                    "sample_id": sample_id, "trajectory_id": episode_id, "episode_id": episode_id,
                    "split": original_split, "task": episode.task, "camera": episode.camera,
                    "window_start_frame": start, "cutoff_frame": cutoff,
                    "cutoff_seconds": episode.timestamps[cutoff], "fps": episode.fps,
                    "observed_times": observed_times.copy(), "future_times": future_times.copy(),
                    "future_offsets_seconds": np.array(config.future_offsets_seconds),
                }
                expected = {"episode_id": episode_id, "task": episode.task, "camera": episode.camera,
                            "window_start_frame": start, "cutoff_seconds": episode.timestamps[cutoff],
                            "observed_times": observed_times, "future_times": future_times, "future_mask": mask}
                row = {
                    "file": payload_path(path.parent, window.get("file")), "metadata": metadata,
                    "expected": expected, "observed_shape": shape,
                    "future_shape": (len(config.future_offsets_seconds), shape[1]),
                    "original_split": original_split,
                    "episode_interval": (
                        str(Path(episode.video_path).resolve()), episode.video_offset_seconds,
                        episode.video_offset_seconds + episode.timestamps[-1],
                    ),
                }
                if payload_hashes is not None:
                    sha = payload_hashes.get(sample_id)
                    if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                        raise ValueError(f"missing or invalid cache payload checksum for {sample_id}")
                    row["payload_sha256"] = sha
                rows.append(row)
        self._initialize(rows, profiles, digests, split, split_manifest, target_manifest, require_future)
        self.provenance["source_manifest_sha256"] = source_digest
        self.provenance["dataset_source"] = dataset_source


def make_libero_embedding_loaders(source_manifest, cache_manifests, *, batch_size, seed=0,
                                  num_workers=0, split_manifest=None, target_manifest=None,
                                  require_future=False):
    """Return train, validation and test DataLoaders; never choose splits implicitly."""
    paths = cache_paths(cache_manifests)
    datasets = [LiberoEmbeddingDataset(
        source_manifest, paths, split=split, split_manifest=split_manifest,
        target_manifest=target_manifest, require_future=require_future,
    ) for split in ("train", "validation", "test")]
    return embedding_loaders(datasets, batch_size=batch_size, seed=seed, num_workers=num_workers)
