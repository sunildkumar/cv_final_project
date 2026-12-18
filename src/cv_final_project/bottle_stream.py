"""Build causal bottle-placement windows and matched oracle comparisons."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import IntEnum
from typing import Literal

import numpy as np

from .video.bottle_oracle_cache import FPS, FRAMES, FUTURE_OFFSET


class Target(IntEnum):
    CONTINUE = 0
    FAIL = 1
    COMPLETE = 2


@dataclass(frozen=True)
class TerminalEvent:
    """Reviewed first terminal event at its confirmation frame."""

    frame: int
    target: Target
    subtype: str | None = None


@dataclass(frozen=True)
class StreamEpisode:
    episode_id: str
    scene_id: str
    frames_total: int
    # Inclusive frame through which a reviewer can rule out an unmarked event.
    # None is appropriate when the available footage has not been adjudicated.
    observed_through: int | None
    terminal: TerminalEvent | None = None
    video_sha256: str | None = None


# Keys give the episode and inclusive frame bounds of a contiguous clip.
ClipKey = tuple[str, int, int]
Representation = Literal["current", "persistence", "oracle", "future"]


@dataclass(frozen=True)
class StreamWindow:
    episode_id: str
    scene_id: str
    split: str
    current_clip: ClipKey
    future_clip: ClipKey
    target: Target | None
    failure_subtype: str | None = None

    @property
    def overlaps(self):
        return self.current_clip[2] >= self.future_clip[1]


def _valid_frame(value):
    return type(value) is int and value >= 0


def _scene_splits(scene_ids, *, assessment=False):
    membership = {}
    for split, scenes in scene_ids.items():
        if split not in ({"assessment"} if assessment else {"train", "validation", "test"}):
            raise ValueError(f"unknown split: {split}")
        for scene in scenes:
            if scene in membership:
                raise ValueError(f"scene registered more than once: {scene}")
            membership[scene] = split
    return membership


def stream_windows(
    episodes: Iterable[StreamEpisode],
    scene_ids: Mapping[str, Iterable[str]],
    *,
    horizon_frames: int = FUTURE_OFFSET,
    stride_frames: int = FPS,
    clip_frames: int = FRAMES,
    assessment: bool = False,
) -> list[StreamWindow]:
    """Sample a fixed episode-relative grid and use (t, t + H] for targets.

    Time uses the common video/annotation frame grid. A confirmed terminal event
    can come from telemetry beyond the recorded footage and still label a row.
    Unmarked intervals need reviewed coverage through the entire horizon.
    """
    if any(type(value) is not int or value <= 0
           for value in (horizon_frames, stride_frames, clip_frames)):
        raise ValueError("horizon, stride, and clip length must be positive integer frame counts")
    membership = _scene_splits(scene_ids, assessment=assessment)
    result = []
    seen = set()
    for episode in episodes:
        if not episode.episode_id or episode.episode_id in seen:
            raise ValueError(f"missing or duplicate episode ID: {episode.episode_id}")
        seen.add(episode.episode_id)
        if episode.scene_id not in membership:
            raise ValueError(f"unregistered scene: {episode.scene_id}")
        coverage = episode.observed_through
        event = episode.terminal
        if (not _valid_frame(episode.frames_total)
                or coverage is not None and not _valid_frame(coverage)):
            raise ValueError(f"invalid footage or annotation coverage: {episode.episode_id}")
        if event is not None and (not _valid_frame(event.frame) or not isinstance(event.target, Target)
                                  or event.target == Target.CONTINUE):
            raise ValueError(f"invalid terminal event: {episode.episode_id}")

        stop = min(episode.frames_total, event.frame) if event is not None else episode.frames_total
        for end in range(clip_frames - 1, stop, stride_frames):
            future_end = end + horizon_frames
            target, subtype = None, None
            if event is not None and event.frame <= future_end:
                target = event.target
                if target == Target.FAIL:
                    subtype = event.subtype
            elif event is not None or (coverage is not None and coverage >= future_end):
                # An adjudicated first terminal event also rules out earlier events.
                target = Target.CONTINUE
            result.append(StreamWindow(
                episode.episode_id, episode.scene_id, membership[episode.scene_id],
                (episode.episode_id, end - clip_frames + 1, end),
                (episode.episode_id, future_end - clip_frames + 1, future_end),
                target, subtype,
            ))
    return result


def dense_cache_clips(cache_episodes, episodes, scene_ids) -> dict[ClipKey, np.ndarray]:
    """Index pooled clips from a verified dynamics cache by physical frame bounds.

    Read the dense stream only. A pooled vector stored as a pair's future becomes
    a causal input at its own endpoint, after all frames in that clip have arrived.
    Every cached episode must match the reviewed footage and the scene register.
    """
    trajectories = {}
    for episode in episodes:
        if episode.episode_id in trajectories:
            raise ValueError(f"duplicate trajectory: {episode.episode_id}")
        trajectories[episode.episode_id] = episode
    membership = _scene_splits(scene_ids)
    clips = {}
    seen = set()
    for cached in cache_episodes:
        row = cached.row
        episode_id = row["episode_id"]
        source = trajectories.get(episode_id)
        if (episode_id in seen or source is None or not source.video_sha256
                or row["video_sha256"] != source.video_sha256
                or row["group_id"] != source.scene_id or row["frames_total"] != source.frames_total
                or row["split"] != membership.get(source.scene_id)):
            raise ValueError(f"cache episode and reviewed footage differ: {episode_id}")
        seen.add(episode_id)

        ends = row["current_ends"]
        future = row["future_ends"]
        indices = row["dense_indices"]
        if (len(future) != len(ends) or any(f != c + FUTURE_OFFSET
                                           for c, f in zip(ends, future, strict=True))
                or any(type(i) is not int or not 0 <= i < len(ends) for i in indices)
                or len(set(indices)) != len(indices)):
            raise ValueError(f"invalid cached pair alignment: {episode_id}")
        if not indices:
            continue
        for role, clip_ends in (("current", ends), ("future", future)):
            features = cached.array(role)
            if (features.ndim != 2 or not features.shape[1]
                    or features.shape[0] != len(clip_ends)
                    or not np.isfinite(features[indices]).all()):
                raise ValueError(f"invalid cached pooled features: {episode_id}")
            for i in indices:
                end = clip_ends[i]
                start = end - FRAMES + 1
                if start < 0 or end >= source.frames_total:
                    raise ValueError(f"cached clip outside reviewed footage: {episode_id}")
                key = (episode_id, start, end)
                if key in clips and not np.array_equal(clips[key], features[i]):
                    raise ValueError(f"conflicting vectors for cached clip: {key}")
                clips[key] = features[i]
    return clips


def stream_coverage(windows, clips):
    """Count windows by split, target, and exact current/future availability."""
    labels = [target.name.lower() for target in Target] + ["unknown"]
    availability = {
        (True, True): "both", (True, False): "current_only",
        (False, True): "future_only", (False, False): "neither",
    }
    result = {}
    for window in windows:
        if window.split not in result:
            result[window.split] = {label: dict.fromkeys(availability.values(), 0) for label in labels}
        target = window.target.name.lower() if window.target is not None else "unknown"
        current = window.current_clip in clips
        future = window.future_clip in clips
        result[window.split][target][availability[current, future]] += 1
    return result


@dataclass(frozen=True)
class StreamBatch:
    features: np.ndarray
    targets: np.ndarray
    windows: tuple[StreamWindow, ...]


def stream_features(windows, clips, split, representation: Representation, *, matched=True):
    """Stack all eligible times for one shared classifier in the requested split.

    Matched comparisons use the same labeled rows for every representation.
    Full-stream current and persistence controls can also use labeled rows
    without future embeddings. No metadata are appended to feature vectors.
    """
    if representation not in {"current", "persistence", "oracle", "future"}:
        raise ValueError(f"unknown stream representation: {representation}")
    if not matched and representation in {"oracle", "future"}:
        raise ValueError("oracle modes require matched rows")
    selected = tuple(window for window in windows if (
        window.split == split and window.target is not None and window.current_clip in clips
        and (not matched or window.future_clip in clips)
    ))
    if not selected:
        raise ValueError(f"no eligible labeled stream windows in split: {split}")
    current = np.stack([clips[window.current_clip] for window in selected])
    if current.ndim != 2 or not current.shape[1] or not np.isfinite(current).all():
        raise ValueError("expected finite current pooled feature vectors")
    features = current
    if representation == "persistence":
        features = np.concatenate((current, current), axis=1)
    elif representation in {"oracle", "future"}:
        future = np.stack([clips[window.future_clip] for window in selected])
        if future.shape != current.shape or not np.isfinite(future).all():
            raise ValueError("expected finite future vectors matching the current feature shape")
        features = future if representation == "future" else np.concatenate((current, future), axis=1)
    targets = np.asarray([window.target for window in selected], dtype=np.int64)
    return StreamBatch(features, targets, selected)


def stream_classification_metrics(targets, predictions):
    """Compute fixed three-class macro-F1 and balanced accuracy over present classes."""
    targets, predictions = np.asarray(targets), np.asarray(predictions)
    if (targets.ndim != 1 or not targets.size or predictions.shape != targets.shape
            or any(values.dtype.kind not in "iu" or not np.isin(values, list(Target)).all()
                   for values in (targets, predictions))):
        raise ValueError("expected paired nonempty integer arrays of stream classes")
    classes = len(Target)
    confusion = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(confusion, (targets, predictions), 1)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    correct = confusion.diagonal()
    precision = correct / np.maximum(1, predicted)
    recall = correct / np.maximum(1, support)
    f1 = 2 * correct / np.maximum(1, support + predicted)
    return {
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall[support > 0].mean()),
        "class_order": [target.name.lower() for target in Target],
        "support": support.tolist(),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "confusion": confusion.tolist(),
    }
