"""Episode-bounded RGB windows and framework-independent batching.

Future clips are supervision, never part of observed inputs. Horizons measure
seconds from the observed cutoff to the FIRST frame of each future clip.
"""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import av
import numpy as np
from PIL import Image


def positive_int(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class Episode:
    episode_id: str
    split: str
    task: str
    camera: str
    video_path: str
    timestamps: tuple[float, ...]
    fps: float
    video_offset_seconds: float = 0.0

    def __post_init__(self):
        if not all(isinstance(x, str) and x for x in
                   (self.episode_id, self.split, self.task, self.camera, self.video_path)):
            raise ValueError("episode identifiers, split, task, camera, and path must be nonempty")
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("fps must be positive and finite")
        if not math.isfinite(self.video_offset_seconds) or self.video_offset_seconds < 0:
            raise ValueError("video offset must be finite and nonnegative")
        times = np.asarray(self.timestamps)
        if times.ndim != 1 or len(times) < 1 or not np.isfinite(times).all() or times[0] < 0:
            raise ValueError("timestamps must be a nonempty finite nonnegative sequence")
        if np.any(np.diff(times) <= 0):
            raise ValueError("timestamps must increase strictly")
        if not np.allclose(times, np.arange(len(times)) / self.fps, atol=1e-4, rtol=0):
            raise ValueError("only constant-rate episodes starting at timestamp zero are supported")


def write_manifest(path: str | Path, episodes: list[Episode], source: dict) -> None:
    path = Path(path)
    if not episodes or len({e.episode_id for e in episodes}) != len(episodes):
        raise ValueError("manifest needs episodes with unique IDs (one selected camera per episode)")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump({"schema_version": 1, "source": source,
                   "episodes": [asdict(e) for e in episodes]}, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_manifest(path: str | Path) -> tuple[list[Episode], dict]:
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported manifest version")
    if not isinstance(manifest.get("source"), dict) or not isinstance(manifest.get("episodes"), list):
        raise ValueError("manifest needs a source object and episode list")
    episodes = []
    seen = set()
    for value in manifest["episodes"]:
        value = dict(value)
        value["timestamps"] = tuple(value["timestamps"])
        value["video_path"] = str((path.parent / value["video_path"]).resolve())
        episode = Episode(**value)
        if episode.episode_id in seen:
            raise ValueError("duplicate episode ID; multiple splits/cameras of one episode are not allowed")
        seen.add(episode.episode_id)
        episodes.append(episode)
    if not episodes:
        raise ValueError("manifest has no episodes")
    return episodes, manifest["source"]


@dataclass(frozen=True)
class WindowConfig:
    frames_per_clip: int = 64
    frame_stride: int = 1
    context_clips: int = 2
    context_stride: int = 16
    window_stride: int = 16
    future_offsets_seconds: tuple[float, ...] = (0.1, 1.0, 2.0)
    resize: tuple[int, int] | None = None  # height, width; optional explicit batching resize

    def __post_init__(self):
        for name in ("frames_per_clip", "frame_stride", "context_clips", "context_stride", "window_stride"):
            positive_int(name, getattr(self, name))
        offsets = self.future_offsets_seconds
        if not isinstance(offsets, tuple) or not offsets or any(not math.isfinite(h) or h <= 0 for h in offsets):
            raise ValueError("future offsets must be a nonempty tuple of positive finite seconds")
        if tuple(sorted(set(offsets))) != offsets:
            raise ValueError("future offsets must be sorted and unique")
        if self.resize is not None:
            if len(self.resize) != 2:
                raise ValueError("resize must be [height, width]")
            for value in self.resize:
                positive_int("resize", value)

    @property
    def observed_span(self):
        return (self.context_clips - 1) * self.context_stride + (self.frames_per_clip - 1) * self.frame_stride

    @classmethod
    def from_json(cls, path):
        values = json.loads(Path(path).read_text())
        for name in ("future_offsets_seconds", "resize"):
            if values.get(name) is not None:
                values[name] = tuple(values[name])
        return cls(**values)


def decode_rgb(path: str | Path, times: np.ndarray, tolerance_seconds: float) -> np.ndarray:
    """Seek and decode requested video timestamps; never choose a future frame.

    Returns uint8 [N,H,W,3]. Only selected frames are materialized. The nearest
    preceding PTS must be within tolerance, otherwise missing frames fail loudly.
    """
    queries = np.asarray(times, dtype=np.float64)
    if not math.isfinite(tolerance_seconds) or tolerance_seconds <= 0:
        raise ValueError("decode tolerance must be positive and finite")
    if queries.ndim != 1 or not len(queries) or not np.isfinite(queries).all() or np.any(queries < 0):
        raise ValueError("decode timestamps must be finite nonnegative [N]")
    unique, inverse = np.unique(queries, return_inverse=True)
    selected, previous, query_index = [], None, 0
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("file has no video stream")
        stream = container.streams.video[0]
        container.seek(int(max(0, unique[0] - 1) * av.time_base), backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError("video frame has no presentation timestamp")
            timestamp = float(frame.pts * frame.time_base)
            while query_index < len(unique) and unique[query_index] < timestamp - 1e-6:
                if previous is None:
                    raise ValueError("video has no frame at or before requested time")
                prev_time, prev_frame = previous
                if unique[query_index] - prev_time > tolerance_seconds:
                    raise ValueError("video timestamp mismatch or missing frame")
                selected.append(prev_frame.to_ndarray(format="rgb24"))
                query_index += 1
            previous = (timestamp, frame)
            if query_index == len(unique):
                break
        while query_index < len(unique):
            if previous is None or unique[query_index] - previous[0] > tolerance_seconds:
                raise ValueError("video ended before the requested frame")
            selected.append(previous[1].to_ndarray(format="rgb24"))
            query_index += 1
    return np.stack(selected)[inverse]


class VideoWindowDataset:
    """Lazy map-style dataset. No file handles or GPU state survive __getitem__."""

    def __init__(self, manifest: str | Path, config: WindowConfig, split: str, *, episode_ids=None):
        episodes, self.source = read_manifest(manifest)
        self.episodes = [e for e in episodes if e.split == split]
        if episode_ids is not None:
            requested = set(episode_ids)
            self.episodes = [e for e in self.episodes if e.episode_id in requested]
            if {e.episode_id for e in self.episodes} != requested:
                raise ValueError("episode selection differs from the requested split")
        if not self.episodes:
            raise ValueError(f"no episodes assigned to split {split!r}")
        self.config = config
        self.index = []
        for i, episode in enumerate(self.episodes):
            # Future starts must lie on actual frames, without silent rounding.
            offsets = np.array(config.future_offsets_seconds) * episode.fps
            if not np.allclose(offsets, np.rint(offsets), atol=1e-6, rtol=0):
                raise ValueError("future offsets must align to each episode's frame rate")
            self.index.extend((i, start) for start in range(
                0, len(episode.timestamps) - config.observed_span, config.window_stride))
        if not self.index:
            raise ValueError("no complete observed windows; shorten context/clip span or use longer episodes")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError(index)
        episode_index, start = self.index[index]
        episode, c = self.episodes[episode_index], self.config
        observed_indices = (start + np.arange(c.context_clips)[:, None] * c.context_stride
                            + np.arange(c.frames_per_clip)[None, :] * c.frame_stride)
        cutoff = int(observed_indices[-1, -1])
        gaps = np.rint(np.array(c.future_offsets_seconds) * episode.fps).astype(int)
        future_indices = (cutoff + gaps[:, None]
                          + np.arange(c.frames_per_clip)[None, :] * c.frame_stride)
        valid = future_indices[:, -1] < len(episode.timestamps)
        times = np.array(episode.timestamps)
        all_indices = np.concatenate([observed_indices.ravel(), future_indices[valid].ravel()])
        rgb = decode_rgb(episode.video_path, times[all_indices] + episode.video_offset_seconds,
                         tolerance_seconds=0.51 / episode.fps)
        if c.resize is not None:
            height, width = c.resize
            rgb = np.stack([np.array(Image.fromarray(frame).resize((width, height), Image.Resampling.BILINEAR))
                            for frame in rgb])
        observed_count = observed_indices.size
        shape = (c.frames_per_clip, *rgb.shape[1:])
        observed = rgb[:observed_count].reshape(c.context_clips, *shape)
        future = np.zeros((len(gaps), *shape), dtype=np.uint8)
        future[valid] = rgb[observed_count:].reshape(int(valid.sum()), *shape)
        future_times = np.full(future_indices.shape, np.nan)
        future_times[valid] = times[future_indices[valid]]
        return {
            "observed": np.ascontiguousarray(observed.transpose(0, 4, 1, 2, 3)),
            "future": np.ascontiguousarray(future.transpose(0, 4, 1, 2, 3)),
            "observed_times": times[observed_indices], "future_times": future_times,
            "future_mask": valid, "cutoff_seconds": times[cutoff],
            "episode_id": episode.episode_id, "task": episode.task, "camera": episode.camera,
            "window_start_frame": start,
        }


def collate_windows(samples: list[dict]) -> dict:
    if not samples:
        raise ValueError("cannot collate an empty batch")
    batch = {}
    for key in samples[0]:
        values = [s[key] for s in samples]
        if isinstance(values[0], (np.ndarray, np.generic, int, float)):
            try:
                batch[key] = np.stack(values)
            except ValueError as exc:
                raise ValueError("batch shapes differ; configure resize or batch homogeneous recordings") from exc
        else:
            batch[key] = values
    return batch


def iter_batches(dataset, batch_size=1, shuffle=False, seed=0, drop_last=False):
    """Deterministic NumPy batches; use a new seed for each training epoch."""
    positive_int("batch_size", batch_size)
    indices = np.arange(len(dataset))
    if shuffle:
        np.random.default_rng(seed).shuffle(indices)
    for start in range(0, len(indices), batch_size):
        chunk = indices[start:start + batch_size]
        if len(chunk) < batch_size and drop_last:
            break
        yield collate_windows([dataset[int(i)] for i in chunk])


def _torch_collate(samples):
    import torch
    return {key: torch.from_numpy(value) if isinstance(value, np.ndarray) else value
            for key, value in collate_windows(samples).items()}


def make_torch_dataloader(dataset, batch_size=1, shuffle=False, seed=0, num_workers=0):
    """Optional PyTorch batching; decoding stays in CPU workers."""
    import torch
    from torch.utils.data import DataLoader
    positive_int("batch_size", batch_size)
    if type(num_workers) is not int or num_workers < 0:
        raise ValueError("num_workers must be a nonnegative integer")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      collate_fn=_torch_collate, generator=generator)
