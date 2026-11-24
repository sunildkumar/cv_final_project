"""Load labeled synthetic-motion embeddings from an exact manifest join."""

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def _load_manifest(path: Path) -> tuple[str, dict]:
    try:
        data = path.read_bytes()
        manifest = json.loads(data)
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read manifest {path}: {exc}") from exc
    if not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int:
        raise ValueError(f"{path} requires an integer schema_version")
    if manifest["schema_version"] != 1:
        raise ValueError(f"unsupported schema_version in {path}")
    return hashlib.sha256(data).hexdigest(), manifest


def _string(record: dict, key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a nonempty string")
    return value


def _sha256(record: dict, key: str) -> str:
    value = _string(record, key)
    if re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError(f"{key} must be a lowercase SHA-256 digest")
    return value


def _int(record: dict, key: str, minimum: int = 0) -> int:
    value = record.get(key)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}")
    return value


def _number(value: Any, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _relative_path(root: Path, record: dict, key: str) -> Path:
    relative = Path(_string(record, key))
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"{key} must stay inside its manifest directory")
    path = (root / relative).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError(f"{key} must stay inside its manifest directory")
    return path


def _index(manifest: dict, name: str) -> dict[str, dict]:
    records = manifest.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"{name} manifest must contain nonempty records")
    rows = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"{name} manifest records must be objects")
        sample_id = _string(record, "sample_id")
        if sample_id in rows:
            raise ValueError(f"duplicate sample ID {sample_id!r} in {name} manifest")
        _string(record, "split")
        _string(record, "trajectory_id")
        rows[sample_id] = record
    return rows


def _clip_ranges(record: dict) -> tuple[tuple[int, int], ...]:
    value = record.get("observed_clip_ranges")
    if not isinstance(value, list) or not value:
        raise ValueError("observed_clip_ranges must contain at least one clip")
    ranges = []
    for pair in value:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(type(bound) is not int for bound in pair)
            or not 0 <= pair[0] <= pair[1]
        ):
            raise ValueError("observed_clip_ranges requires inclusive [start, end] pairs")
        ranges.append(tuple(pair))
    for previous, current in zip(ranges, ranges[1:]):
        if current[0] <= previous[0] or current[1] <= previous[1]:
            raise ValueError("observed_clip_ranges must be strictly ordered")
    return tuple(ranges)


def _source_video(record: dict, key: str, root: Path) -> tuple:
    entry = record.get(key)
    if not isinstance(entry, dict):
        raise ValueError(f"{key} video entry must be an object")
    path = _relative_path(root, entry, "path")
    digest = _sha256(entry, "sha256")
    fps = _number(entry.get("fps"), f"{key} fps")
    if fps <= 0:
        raise ValueError(f"{key} fps must be positive")
    width = _int(entry, "width", 2)
    height = _int(entry, "height", 2)
    start = _int(entry, "frame_offset")
    count = _int(entry, "frame_count", 1)
    if "local_frame_range" in entry and entry["local_frame_range"] != [0, count - 1]:
        raise ValueError(f"{key} local_frame_range must match frame_count")
    return path, digest, fps, width, height, start, start + count - 1


def _check_split(
    index: dict, value: str | Path, split: str, identity_name: str
) -> None:
    if index.setdefault(value, split) != split:
        raise ValueError(f"{identity_name} {value!r} appears across splits")


class SyntheticEmbeddingDataset(Dataset):
    """Labeled windows for one split, in source manifest order.

    Each example is a dictionary with `observed_embeddings` of shape [S,D],
    normalized `target_xy` of shape [2], and a separate `metadata` dictionary.
    An auxiliary cache also provides `future_embeddings` [K,D] and
    `future_mask` [K]. With `require_future=True`, the selected split must
    provide one valid auxiliary target per example when each payload is read.
    Source videos are not read.

    Use `make_synthetic_embedding_loaders` for reproducible train shuffling and
    ordered evaluation over the standard pilot splits.
    """

    def __init__(
        self,
        source_manifest: str | Path,
        cache_manifest: str | Path,
        *,
        split: str,
        require_future: bool = False,
    ) -> None:
        source_path = Path(source_manifest).resolve()
        cache_path = Path(cache_manifest).resolve()
        source_digest, source = _load_manifest(source_path)
        _, cache = _load_manifest(cache_path)
        if _sha256(cache, "source_manifest_sha256") != source_digest:
            raise ValueError("cache source_manifest_sha256 does not match source manifest bytes")
        source_rows = _index(source, "source")
        cache_rows = _index(cache, "cache")
        if source_rows.keys() != cache_rows.keys():
            missing = sorted(source_rows.keys() - cache_rows.keys())
            extra = sorted(cache_rows.keys() - source_rows.keys())
            raise ValueError(f"inexact source/cache join: missing={missing[:5]}, extra={extra[:5]}")

        trajectories: dict[str, str] = {}
        observed_paths: dict[Path, str] = {}
        source_observations: dict[str, str] = {}
        decoded_observations: dict[str, str] = {}
        latest_clips: dict[str, str] = {}
        source_future_paths: set[Path] = set()
        source_future_hashes: set[str] = set()
        cache_files: set[Path] = set()
        cache_modes: set[bool] = set()
        self._rows = []
        for sample_id, label in source_rows.items():
            encoded = cache_rows[sample_id]
            try:
                row = self._join_row(label, encoded, source_path.parent, cache_path.parent)
                metadata = row["metadata"]
                row_split = metadata["split"]
                _check_split(trajectories, metadata["trajectory_id"], row_split, "trajectory ID")
                _check_split(observed_paths, row["observed_path"], row_split, "observed video path")
                _check_split(
                    source_observations, encoded["observed_sha256"], row_split, "observed video hash"
                )
                _check_split(
                    decoded_observations, row["window_sha256"], row_split, "decoded window hash"
                )
                _check_split(latest_clips, row["latest_clip_sha256"], row_split, "latest clip hash")
                source_future_paths.add(row["future_path"])
                source_future_hashes.add(label["future"]["sha256"])
                if row["file"] in cache_files:
                    raise ValueError("duplicate cache file across sample IDs")
                cache_files.add(row["file"])
                cache_modes.add(row["has_future"])
            except ValueError as exc:
                raise ValueError(f"sample {sample_id!r}: {exc}") from exc
            if row_split == split:
                self._rows.append(row)

        if source_future_paths.intersection(observed_paths) or source_future_hashes.intersection(
            source_observations
        ):
            raise ValueError("source video identity is reused across observed and future roles")
        if not self._rows:
            raise ValueError(f"no samples for split {split!r}")
        if len(cache_modes) != 1:
            raise ValueError("cache mixes examples with and without auxiliary targets")
        if require_future and not self._rows[0]["has_future"]:
            raise ValueError("require_future needs a cache with auxiliary targets")
        self._require_future = require_future

        first = self._load_arrays(self._rows[0])
        self._observed_shape = first["observed_embeddings"].shape
        self._future_shape = first["future_embeddings"].shape if "future_embeddings" in first else None

    @staticmethod
    def _join_row(label: dict, encoded: dict, source_root: Path, cache_root: Path) -> dict:
        for key in ("split", "trajectory_id"):
            if label[key] != encoded[key]:
                raise ValueError(f"source/cache {key} mismatch")
        path, digest, fps, width, height, start, end = _source_video(
            label, "observed", source_root
        )
        future_path, future_digest, future_fps, future_width, future_height, next_start, next_end = (
            _source_video(label, "future", source_root)
        )
        if path == future_path or (fps, width, height) != (future_fps, future_width, future_height):
            raise ValueError("observed and future videos must be distinct with identical geometry and fps")
        if _sha256(encoded, "observed_sha256") != digest:
            raise ValueError("source/cache observed_sha256 mismatch")
        if "future_sha256" not in encoded:
            raise ValueError("cache requires future_sha256, which can be null")
        has_future = encoded["future_sha256"] is not None
        if has_future and _sha256(encoded, "future_sha256") != future_digest:
            raise ValueError("source/cache future_sha256 mismatch")

        cutoff = _int(label, "cutoff_frame")
        target = _int(label, "target_frame")
        ranges = _clip_ranges(label)
        if _int(encoded, "cutoff_frame") != cutoff or _clip_ranges(encoded) != ranges:
            raise ValueError("source/cache observed timing mismatch")
        if cutoff != end or ranges[0][0] < start or ranges[-1][1] != cutoff:
            raise ValueError("observed clip ranges must be within the observed video and end at cutoff")
        if next_start != cutoff + 1 or not next_start <= target <= next_end:
            raise ValueError("future recording must follow cutoff and contain target_frame")
        if not math.isclose(target - cutoff, 3.0 * fps, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError("target_frame must be +3 seconds from cutoff")
        if "future_clip_range" in encoded:
            expected = [next_start, next_end] if has_future else None
            if encoded["future_clip_range"] != expected:
                raise ValueError("source/cache future clip timing mismatch")
        pixel_xy = label.get("target_xy")
        if not isinstance(pixel_xy, list) or len(pixel_xy) != 2:
            raise ValueError("target_xy must be a two-coordinate list")
        x, y = (_number(value, "target_xy") for value in pixel_xy)
        if not (0 <= x <= width - 1 and 0 <= y <= height - 1):
            raise ValueError("target_xy must be inside the native canvas")
        return {
            "file": _relative_path(cache_root, encoded, "file"),
            "has_future": has_future,
            "window_sha256": _sha256(encoded, "observed_window_sha256"),
            "latest_clip_sha256": _sha256(encoded, "latest_clip_sha256"),
            "observed_path": path,
            "future_path": future_path,
            "ranges": ranges,
            "future_bounds": (next_start, next_end),
            "target_xy": (x / (width - 1), y / (height - 1)),
            "metadata": {
                "sample_id": label["sample_id"],
                "trajectory_id": label["trajectory_id"],
                "split": label["split"],
                "width": width,
                "height": height,
                "cutoff_frame": cutoff,
                "target_frame": target,
            },
        }

    def _load_arrays(self, row: dict) -> dict[str, np.ndarray]:
        try:
            with np.load(row["file"], allow_pickle=False) as arrays:
                names = set(arrays.files)
                metadata = row["metadata"]
                for key, expected in (
                    ("sample_id", metadata["sample_id"]),
                    ("cutoff_frame", metadata["cutoff_frame"]),
                    ("observed_clip_ranges", row["ranges"]),
                ):
                    if key not in names:
                        raise ValueError(f"payload requires {key}")
                    actual = arrays[key]
                    expected_array = np.asarray(expected)
                    compatible_kind = actual.dtype.kind == "U" if key == "sample_id" else actual.dtype.kind in "iu"
                    if not compatible_kind or not np.array_equal(actual, expected_array):
                        raise ValueError(f"payload {key} differs from manifest")
                for key in ("trajectory_id", "split"):
                    if key in names and not np.array_equal(arrays[key], np.asarray(metadata[key])):
                        raise ValueError(f"payload {key} differs from manifest")
                observed = arrays["observed_embeddings"]
                result = {"observed_embeddings": observed}
                future_keys = {"future_embeddings", "future_mask", "future_clip_ranges"}
                optional = names & future_keys
                if row["has_future"]:
                    missing = future_keys - optional
                    if missing:
                        raise ValueError(f"auxiliary payload requires {', '.join(sorted(missing))}")
                    future = arrays["future_embeddings"]
                    result.update(future_embeddings=future, future_mask=arrays["future_mask"])
                    bounds = arrays["future_clip_ranges"]
                    if bounds.dtype.kind not in "iu" or not np.array_equal(bounds, [row["future_bounds"]]):
                        raise ValueError("payload future_clip_ranges must match the declared future range")
                elif optional:
                    raise ValueError("payload has unexpected auxiliary arrays")
        except (OSError, KeyError, TypeError, ValueError, BadZipFile) as exc:
            raise ValueError(f"invalid cache payload {row['file']}: {exc}") from exc

        if observed.ndim != 2 or observed.shape[0] != len(row["ranges"]) or observed.shape[1] == 0:
            raise ValueError(f"{row['file']}: observed_embeddings must match [S,D] and declared ranges")
        for key in ("observed_embeddings", "future_embeddings"):
            if key in result and (result[key].dtype != np.float32 or not np.isfinite(result[key]).all()):
                raise ValueError(f"{row['file']}: {key} must contain finite float32 values")
        if row["has_future"]:
            future, mask = result["future_embeddings"], result["future_mask"]
            if future.shape != (1, observed.shape[1]):
                raise ValueError(f"{row['file']}: future_embeddings must match [1,D]")
            if mask.dtype != np.bool_ or mask.shape != (future.shape[0],):
                raise ValueError(f"{row['file']}: future_mask must be boolean [K]")
            if self._require_future and (mask.shape != (1,) or not mask[0]):
                raise ValueError(f"{row['file']}: require_future needs one valid future target")
        return result

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> dict:
        row = self._rows[index]
        arrays = self._load_arrays(row)
        if arrays["observed_embeddings"].shape != self._observed_shape or (
            self._future_shape is not None and arrays["future_embeddings"].shape != self._future_shape
        ):
            raise ValueError(f"{row['file']}: cache embedding shapes differ within the split")
        return {
            **{key: torch.from_numpy(value) for key, value in arrays.items()},
            "target_xy": torch.tensor(row["target_xy"], dtype=torch.float32, device="cpu"),
            "metadata": dict(row["metadata"]),
        }


def make_synthetic_embedding_loaders(
    source_manifest: str | Path,
    cache_manifest: str | Path,
    *,
    batch_size: int,
    seed: int = 0,
    require_future: bool = False,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Return train, validation, and test loaders in that order.

    Training shuffles from a seeded CPU generator. Validation and test preserve
    source order. Every split keeps its final partial batch.
    """
    loaders = []
    for split in ("train", "validation", "test"):
        dataset = SyntheticEmbeddingDataset(
            source_manifest, cache_manifest, split=split, require_future=require_future
        )
        loaders.append(
            DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=split == "train",
                generator=torch.Generator(device="cpu").manual_seed(seed),
                num_workers=num_workers,
                drop_last=False,
            )
        )
    train_loader, validation_loader, test_loader = loaders
    return train_loader, validation_loader, test_loader
