"""Deterministic paired video export for the synthetic forecasting pilot."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess

import av
import numpy as np

from .synthetic import MotionConfig, MotionDataset, MotionSample, positions_at, render_frames


FPS = 9
OBSERVED_FRAMES = 73
FUTURE_FRAMES = 64
CUTOFF_FRAME = OBSERVED_FRAMES - 1
TARGET_OFFSET = 27
OBSERVED_CLIP_RANGES = ((0, 63), (9, 72))


def paired_motion_config(overrides: dict | None = None) -> MotionConfig:
    """Build the paired-video profile with editable non-timing settings."""
    if overrides is not None and not isinstance(overrides, dict):
        raise ValueError("paired-video config must be a JSON object")
    settings = {
        "width": 80,
        "height": 80,
        "acceleration_min": 0.05,
        "acceleration_max": 0.15,
    }
    timing = {
        "context_frames": OBSERVED_FRAMES,
        "dt": 1 / FPS,
        # The second horizon reserves visibility through the final future frame.
        "horizons": [TARGET_OFFSET, FUTURE_FRAMES],
    }
    settings.update(overrides or {})
    for key, value in timing.items():
        if key in settings and settings[key] != value:
            raise ValueError(f"paired-video requires {key}={value!r}")
    settings.update(timing)
    return MotionConfig.from_dict(settings)


def _write_video(root: Path, path: Path, frames: np.ndarray, offset: int) -> dict:
    count, height, width = frames.shape
    with av.open(str(root / path), mode="w", format="matroska") as container:
        stream = container.add_stream("ffv1", rate=FPS)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "gray"
        for pixels in frames:
            frame = av.VideoFrame.from_ndarray(pixels, format="gray")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return {
        "path": path.as_posix(),
        "sha256": hashlib.sha256((root / path).read_bytes()).hexdigest(),
        "fps": FPS,
        "frame_count": count,
        "width": width,
        "height": height,
        "frame_offset": offset,
        "local_frame_range": [0, count - 1],
    }


def _trajectory_id(sample: MotionSample) -> str:
    # Exclude split and sample ID so the same physical trajectory cannot be
    # relabeled into a second split, even if its rendered appearance changes.
    vectors = (sample.initial_position, sample.initial_velocity, sample.acceleration)
    # Opposite floating-point zero signs describe the same physical vector.
    normalized = [np.where(vector == 0, 0.0, vector).tolist() for vector in vectors]
    parameters = [*normalized, FPS, OBSERVED_FRAMES + FUTURE_FRAMES]
    canonical = json.dumps(parameters, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def _environment() -> dict:
    revision, dirty = None, None
    module = Path(__file__).resolve()
    checkout = module.parents[2]
    try:
        if module.relative_to(checkout).parts == (
            "src", "cv_final_project", "synthetic_video.py"
        ) and (checkout / "pyproject.toml").is_file():
            git = ["git", "-C", str(checkout)]
            options = {"text": True, "stderr": subprocess.DEVNULL}
            root = subprocess.check_output([*git, "rev-parse", "--show-toplevel"], **options)
            if Path(root.strip()).resolve() == checkout:
                revision = subprocess.check_output([*git, "rev-parse", "HEAD"], **options).strip()
                dirty = bool(subprocess.check_output([*git, "status", "--porcelain"], **options).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    return {
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "av": version("av"),
        "ffmpeg_libraries": av.library_versions,
        "platform": platform.platform(),
        "device": "CPU",
        "git_revision": revision,
        "git_dirty": dirty,
    }


def export_paired_videos(config: MotionConfig, output: Path) -> dict:
    """Write observed and future videos and publish the source manifest last."""
    if (
        config.context_frames != OBSERVED_FRAMES
        or config.dt != 1 / FPS
        or config.horizons != (TARGET_OFFSET, FUTURE_FRAMES)
    ):
        raise ValueError("paired export requires the paired-video timing profile")
    environment = _environment()
    output.mkdir(parents=True, exist_ok=False)
    future_times = np.arange(OBSERVED_FRAMES, OBSERVED_FRAMES + FUTURE_FRAMES) * config.dt
    records = []
    seen_trajectories = set()
    for split in config.splits:
        observed_dir = Path(split.name) / "observed"
        future_dir = Path(split.name) / "future"
        (output / observed_dir).mkdir(parents=True)
        (output / future_dir).mkdir()
        for index, sample in enumerate(MotionDataset(config, split.name)):
            trajectory_id = _trajectory_id(sample)
            if trajectory_id in seen_trajectories:
                raise ValueError(f"duplicate trajectory: {sample.sample_id}")
            seen_trajectories.add(trajectory_id)

            future_positions = positions_at(
                future_times, sample.initial_position,
                sample.initial_velocity, sample.acceleration,
            )
            future_frames = render_frames(
                future_positions, config, sample.radius, sample.shape
            )
            filename = f"{index:06d}.mkv"
            observed = _write_video(output, observed_dir / filename, sample.frames[:, 0], 0)
            future = _write_video(
                output, future_dir / filename, future_frames[:, 0], OBSERVED_FRAMES
            )
            records.append({
                "sample_id": sample.sample_id,
                "trajectory_id": trajectory_id,
                "split": split.name,
                "observed": observed,
                "future": future,
                "observed_clip_ranges": [list(bounds) for bounds in OBSERVED_CLIP_RANGES],
                "cutoff_frame": CUTOFF_FRAME,
                "target_frame": CUTOFF_FRAME + TARGET_OFFSET,
                "target_xy": sample.target_positions[0].tolist(),
            })

    manifest = {
        "schema_version": 1,
        "config": config.to_dict(),
        "environment": environment,
        "video_encoding": {"container": "matroska", "codec": "ffv1", "pixel_format": "gray"},
        "records": records,
    }
    pending_manifest = output / "manifest.json.tmp"
    pending_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    pending_manifest.replace(output / "manifest.json")
    return manifest
