"""Cache frozen clip embeddings from observed videos and optional paired targets."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import re
import time

import av
import numpy as np

from .encoder import MODEL_ID, MODEL_REVISION, FrozenVJEPAEncoder

_VIDEO_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4", ".webm"}


@dataclass(frozen=True)
class Video:
    path: Path
    fps: Fraction
    frame_offset: int
    sha256: str | None = None
    frame_count: int | None = None
    width: int | None = None
    height: int | None = None


@dataclass(frozen=True)
class Example:
    sample_id: str
    trajectory_id: str
    split: str
    observed: Video
    ranges: tuple[tuple[int, int], ...]
    cutoff: int
    future: Video | None = None


def _integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _identifier(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _rate(value):
    try:
        if isinstance(value, bool):
            raise ValueError
        rate = Fraction(str(value))
        if rate > 0:
            return rate
    except (ValueError, ZeroDivisionError):
        pass
    raise ValueError("fps must be a positive finite frame rate")


def _sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _video(record, root):
    path = Path(_identifier(record["path"], "path"))
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("video path must be relative to the source manifest")
    path = (root / path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("video path escapes the source manifest directory")
    sha = record["sha256"]
    if not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{64}", sha):
        raise ValueError("sha256 must have 64 lowercase hexadecimal digits")
    count = _integer(record["frame_count"], "frame_count", 1)
    if "local_frame_range" in record and record["local_frame_range"] != [0, count - 1]:
        raise ValueError("valid local frame range must describe the complete video")
    return Video(
        path,
        _rate(record["fps"]),
        _integer(record["frame_offset"], "frame_offset"),
        sha,
        count,
        _integer(record["width"], "width", 1),
        _integer(record["height"], "height", 1),
    )


def _ranges(raw_ranges, cutoff, offset):
    if not raw_ranges:
        raise ValueError("at least one observed clip range is required")
    ranges = tuple(
        (_integer(start, "clip start", offset), _integer(end, "clip end", offset))
        for start, end in raw_ranges
    )
    if any(not start <= end <= cutoff for start, end in ranges):
        raise ValueError("observed clip ranges must end at or before cutoff_frame")
    if any(a[0] >= b[0] or a[1] >= b[1] for a, b in zip(ranges, ranges[1:])):
        raise ValueError("observed clip ranges must be in chronological order")
    if ranges[-1][1] != cutoff:
        raise ValueError("last observed clip must end at cutoff_frame")
    return ranges


def _manifest_examples(source, folder, include_future):
    payload = source.read_bytes()
    manifest = json.loads(payload)
    if (not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] != 1
            or not isinstance(manifest.get("records"), list) or not manifest["records"]):
        raise ValueError("expected a schema_version 1 source manifest with records")

    seen_ids, trajectory_splits, observed_paths, future_paths = set(), {}, set(), set()
    examples = []
    for index, row in enumerate(manifest["records"]):
        try:
            sample_id = _identifier(row["sample_id"], "sample_id")
            trajectory = _identifier(row["trajectory_id"], "trajectory_id")
            split = _identifier(row["split"], "split")
            if sample_id in seen_ids:
                raise ValueError(f"duplicate sample_id: {sample_id}")
            if trajectory_splits.setdefault(trajectory, split) != split:
                raise ValueError(f"trajectory spans multiple splits: {trajectory}")
            observed = _video(row["observed"], source.parent)
            if not observed.path.is_relative_to(folder):
                raise ValueError("observed path is outside the observed folder")
            if "future" in observed.path.relative_to(source.parent).parts[:-1]:
                raise ValueError("observed path falls within a future folder")
            if observed.path in observed_paths:
                raise ValueError("duplicate or aliased observed video path")
            cutoff = _integer(row["cutoff_frame"], "cutoff_frame", observed.frame_offset)
            ranges = _ranges(row["observed_clip_ranges"], cutoff, observed.frame_offset)
            if observed.frame_offset + observed.frame_count - 1 != cutoff:
                raise ValueError("observed video must end at cutoff_frame")
            future = _video(row["future"], source.parent) if row["future"] is not None else None
            if include_future and future is None:
                raise ValueError("future video required with --include-future")
            if future is not None:
                if future.path.parent == observed.path.parent or future.path in future_paths:
                    raise ValueError("future videos must be distinct files in a separate folder")
                if future.frame_offset != cutoff + 1:
                    raise ValueError("future frame_offset must be cutoff_frame + 1")
                if (future.fps, future.width, future.height) != (
                    observed.fps, observed.width, observed.height
                ):
                    raise ValueError("future cadence and geometry must match the observed video")
                target = _integer(row["target_frame"], "target_frame", cutoff + 1)
                if not future.frame_offset <= target < future.frame_offset + future.frame_count:
                    raise ValueError("target_frame falls outside the future video")
                future_paths.add(future.path)
            seen_ids.add(sample_id)
            observed_paths.add(observed.path)
            examples.append(Example(sample_id, trajectory, split, observed, ranges, cutoff, future))
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"source record {index}: {exc}") from exc
    future_folders = {path.parent for path in future_paths}
    if any(future_folders.intersection(path.parents) for path in observed_paths):
        raise ValueError("observed path aliases or falls within a declared future folder")
    return examples, hashlib.sha256(payload).hexdigest()


def _folder_examples(folder, fps, ranges, cutoff):
    cutoff = _integer(cutoff, "cutoff_frame")
    ranges = _ranges(ranges, cutoff, 0)
    fps = _rate(fps)
    files = sorted(path for path in folder.iterdir() if path.suffix.lower() in _VIDEO_EXTENSIONS)
    if not files:
        raise ValueError(f"no supported videos in {folder}")
    examples = []
    for path in files:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"observation must be a regular video file: {path}")
        examples.append(Example(path.name, path.name, "unlabeled", Video(path, fps, 0), ranges, cutoff))
    return examples


def _read_clips(video, ranges, frames_per_clip, *, intra_only=False):
    if any(end - start + 1 != frames_per_clip for start, end in ranges):
        raise ValueError(f"encoder requires {frames_per_clip} real frames per clip: {video.path}")
    indices = {i - video.frame_offset for start, end in ranges for i in range(start, end + 1)}
    frames = {}
    first_pts = None
    shape = None
    count = 0
    try:
        actual_sha = _sha256(video.path)
        if video.sha256 is not None and actual_sha != video.sha256:
            raise ValueError(f"sha256 mismatch: {video.path}")
        with av.open(str(video.path)) as container:
            if len(container.streams.video) != 1:
                raise ValueError(f"expected exactly one video stream: {video.path}")
            for index, frame in enumerate(container.decode(container.streams.video[0])):
                count = index + 1
                if intra_only and (not frame.key_frame or frame.pict_type != av.video.frame.PictureType.I):
                    raise ValueError(f"expected intra-only video at frame {index}: {video.path}")
                if frame.pts is None or frame.time_base is None:
                    raise ValueError(f"missing frame timestamp: {video.path}")
                time_base = Fraction(frame.time_base)
                pts = frame.pts * time_base
                if first_pts is None:
                    if intra_only and pts != 0:
                        raise ValueError(f"expected zero-based timestamp: {video.path}")
                    first_pts = pts
                elif pts <= previous_pts or abs(pts - first_pts - index / video.fps) >= time_base:
                    raise ValueError(f"frame cadence mismatch at frame {index}: {video.path}")
                previous_pts = pts
                dimensions = (frame.width, frame.height)
                if shape is None:
                    shape = dimensions
                if dimensions != shape or (
                    video.width is not None and dimensions != (video.width, video.height)
                ):
                    raise ValueError(f"frame geometry mismatch at frame {index}: {video.path}")
                if index in indices:
                    frames[index] = frame.to_ndarray(format="rgb24")
    except (OSError, av.FFmpegError) as exc:
        raise ValueError(f"cannot read video {video.path}: {exc}") from exc
    if video.frame_count is not None and count != video.frame_count:
        raise ValueError(f"frame count mismatch: expected {video.frame_count}, decoded {count}: {video.path}")
    if frames.keys() != indices:
        raise ValueError(f"video is too short for requested frames: {video.path}")
    clips = np.stack([
        np.stack([frames[i - video.frame_offset] for i in range(start, end + 1)])
        for start, end in ranges
    ])
    return np.ascontiguousarray(clips.transpose(0, 4, 1, 2, 3)), actual_sha


def _embeddings(encoder, clips, width=None):
    values = np.asarray(encoder.encode(clips), dtype=np.float32)
    if (values.ndim != 2 or values.shape[0] != len(clips) or values.shape[1] < 1
            or (width is not None and values.shape[1] != width)
            or not np.isfinite(values).all()):
        raise ValueError("encoder must return finite embeddings with one row per clip and consistent width")
    return values


def _decoded_sha256(pixels):
    digest = hashlib.sha256(json.dumps(list(pixels.shape), separators=(",", ":")).encode())
    digest.update(memoryview(pixels).cast("B"))
    return digest.hexdigest()


def _check_video_role(roles, sha256, role, sample):
    if roles.setdefault(sha256, role) != role:
        raise ValueError(f"observed and future videos have identical encoded bytes: {sample}")


def _package_versions():
    result = {}
    for name in ("av", "numpy", "torch", "torchvision", "transformers", "huggingface-hub"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def cache_video_folder(
    observed_folder, output, encoder, *, source_manifest=None, include_future=False,
    fps=None, observed_clip_ranges=None, cutoff_frame=None,
    benchmark_train_count=None, benchmark_train_offset=0,
):
    """Write one archive per video. Benchmark selection is train-only and partial."""
    benchmark_train_offset = _integer(benchmark_train_offset, "benchmark train offset")
    if benchmark_train_count is not None:
        benchmark_train_count = _integer(benchmark_train_count, "benchmark train count", 1)
        if source_manifest is None:
            raise ValueError("benchmark selection requires a source manifest")
    elif benchmark_train_offset:
        raise ValueError("benchmark train offset requires a count")
    folder = Path(observed_folder).resolve()
    if not folder.is_dir():
        raise ValueError(f"observed folder does not exist: {folder}")
    if source_manifest is None:
        if include_future:
            raise ValueError("--include-future requires a source manifest")
        examples = _folder_examples(folder, fps, observed_clip_ranges, cutoff_frame)
        source_sha = None
    else:
        if any(value is not None for value in (fps, observed_clip_ranges, cutoff_frame)):
            raise ValueError("explicit sampling flags cannot be combined with a source manifest")
        examples, source_sha = _manifest_examples(Path(source_manifest).resolve(), folder, include_future)

    if benchmark_train_count is not None:
        train = [sample for sample in examples if sample.split == "train"]
        stop = benchmark_train_offset + benchmark_train_count
        if stop > len(train):
            raise ValueError("benchmark selection exceeds available train examples")
        examples = train[benchmark_train_offset:stop]

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    width = None
    records = []
    windows = {}
    latest_clips = {}
    video_roles = {}
    processing_start = time.perf_counter()
    for index, sample in enumerate(examples):
        clips, observed_sha = _read_clips(sample.observed, sample.ranges, encoder.frames_per_clip)
        future_sha = None
        future_range = None
        if include_future:
            _check_video_role(video_roles, observed_sha, "observed", sample.sample_id)
            future = sample.future
            future_range = (future.frame_offset, future.frame_offset + future.frame_count - 1)
            future_clips, future_sha = _read_clips(future, (future_range,), encoder.frames_per_clip)
            _check_video_role(video_roles, future_sha, "future", sample.sample_id)
        fingerprint = _decoded_sha256(clips)
        latest_fingerprint = _decoded_sha256(clips[-1])
        prior_split = windows.setdefault(fingerprint, sample.split)
        if prior_split != sample.split:
            raise ValueError(f"duplicate decoded observed window across splits: {sample.sample_id}")
        if latest_clips.setdefault(latest_fingerprint, sample.split) != sample.split:
            raise ValueError(f"duplicate decoded latest observed clip across splits: {sample.sample_id}")
        values = _embeddings(encoder, clips, width)
        width = values.shape[1]
        filename = f"{index:08d}.npz"
        arrays = {
            "observed_embeddings": values,
            "sample_id": np.asarray(sample.sample_id),
            "observed_clip_ranges": np.asarray(sample.ranges, dtype=np.int64),
            "cutoff_frame": np.asarray(sample.cutoff, dtype=np.int64),
        }
        if include_future:
            arrays["future_embeddings"] = _embeddings(encoder, future_clips, width)
            arrays["future_mask"] = np.ones(1, dtype=np.bool_)
            arrays["future_clip_ranges"] = np.asarray([future_range], dtype=np.int64)
        np.savez_compressed(output / filename, **arrays)
        records.append({
            "sample_id": sample.sample_id,
            "trajectory_id": sample.trajectory_id,
            "split": sample.split,
            "file": filename,
            "observed_path": sample.observed.path.relative_to(folder).as_posix(),
            "observed_sha256": observed_sha,
            "future_sha256": future_sha,
            "observed_window_sha256": fingerprint,
            "latest_clip_sha256": latest_fingerprint,
            "observed_clip_ranges": [list(pair) for pair in sample.ranges],
            "cutoff_frame": sample.cutoff,
            "fps": str(sample.observed.fps),
            "future_clip_range": list(future_range) if future_range is not None else None,
            "embedding_shape": list(values.shape),
        })
    processing_seconds = time.perf_counter() - processing_start
    report = {
        "schema_version": 1,
        "source_manifest_sha256": source_sha,
        "model_id": getattr(encoder, "model_id", "injected-test-encoder"),
        "model_revision": getattr(encoder, "revision", None),
        "frames_per_clip": encoder.frames_per_clip,
        "preprocessing": "decoded RGB, selected real frames, checkpoint spatial preprocessing",
        "pooling": "encoder token mean per clip",
        "embedding_dtype": "float32",
        "embedding_width": width,
        "device": str(encoder.device),
        "packages": _package_versions(),
        "include_future": include_future,
        "records": records,
    }
    if benchmark_train_count is not None:
        report["partial_benchmark"] = {
            "split": "train",
            "offset": benchmark_train_offset,
            "count": benchmark_train_count,
            "record_processing_seconds": processing_seconds,
        }
    temporary_manifest = output / ".manifest.json.tmp"
    temporary_manifest.write_text(json.dumps(report, indent=2) + "\n")
    temporary_manifest.rename(output / "manifest.json")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observed-folder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--include-future", action="store_true")
    parser.add_argument("--fps")
    parser.add_argument("--observed-clip-range", type=int, nargs=2, action="append", metavar=("START", "END"))
    parser.add_argument("--cutoff-frame", type=int)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--clip-batch-size", type=int, default=1)
    args = parser.parse_args(argv)
    explicit = (args.fps, args.observed_clip_range, args.cutoff_frame)
    if args.source_manifest is None and (args.include_future or any(x is None for x in explicit)):
        parser.error("provide all sampling flags for unlabeled use, or --source-manifest for paired data")
    if args.source_manifest is not None and any(x is not None for x in explicit):
        parser.error("sampling flags cannot be combined with --source-manifest")
    if not re.fullmatch(r"[0-9a-f]{40}", args.model_revision):
        parser.error("--model-revision must be a full 40-character commit SHA")
    if args.clip_batch_size < 1:
        parser.error("--clip-batch-size must be positive")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    encoder = FrozenVJEPAEncoder.from_pretrained(
        model_id=MODEL_ID, revision=args.model_revision, device=args.device,
        clip_batch_size=args.clip_batch_size,
    )
    try:
        report = cache_video_folder(
            args.observed_folder, args.output, encoder, source_manifest=args.source_manifest,
            include_future=args.include_future, fps=args.fps, observed_clip_ranges=args.observed_clip_range,
            cutoff_frame=args.cutoff_frame,
        )
    except (ValueError, OSError) as exc:
        parser.exit(1, f"folder cache failed: {exc}\n")
    print(f"Cached {len(report['records'])} windows in {args.output}")


if __name__ == "__main__":
    main()
