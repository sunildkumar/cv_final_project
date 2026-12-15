"""Task-neutral PyTorch datasets for completed frozen-embedding caches.

Only observed_embeddings are model inputs. Future arrays and explicit targets
are separate supervision. This module never reads videos or runs an encoder.
"""

from copy import deepcopy
from fractions import Fraction
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def read_json(path):
    path = Path(path).resolve()
    try:
        payload = path.read_bytes()
        value = json.loads(payload)
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read manifest {path}: {exc}") from exc
    if not isinstance(value, dict) or type(value.get("schema_version")) is not int or value["schema_version"] != 1:
        raise ValueError(f"{path}: expected schema_version 1")
    return value, hashlib.sha256(payload).hexdigest()


def text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def cache_paths(paths):
    if isinstance(paths, (str, Path)):
        paths = [paths]
    result = [Path(p).resolve() for p in paths]
    if not result or len(set(result)) != len(result):
        raise ValueError("provide distinct cache manifest paths")
    return result


def payload_path(root, relative):
    relative = Path(text(relative, "cache file"))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("cache file must stay inside its manifest directory")
    resolved = (root / relative).resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError("cache file escapes its manifest directory")
    return resolved


def bound_sidecar(path, digests):
    value, digest = read_json(path)
    actual = value.get("cache_manifest_sha256s")
    if (not isinstance(actual, list) or any(not isinstance(x, str) for x in actual)
            or sorted(actual) != sorted(digests)):
        raise ValueError("sidecar cache_manifest_sha256s must match the exact cache inventory")
    return value, digest


def checked_shapes(value, name, dimensions):
    if not isinstance(value, (list, tuple)) or len(value) != dimensions:
        raise ValueError(f"{name} must have {dimensions} dimensions")
    return tuple(integer(v, name, 1) for v in value)


class CachedEmbeddingDataset(Dataset):
    """Read the common folder embedder's records, without synthetic XY assumptions.

    Optional split/target sidecars bind to exact cache-manifest hashes. A source
    manifest can additionally bind the cache to its original ID/split inventory.
    For the earlier LIBERO windows layout use LiberoEmbeddingDataset instead.
    """

    def __init__(self, cache_manifests, *, split, source_manifest=None,
                 split_manifest=None, target_manifest=None, require_future=False):
        rows, profiles, digests = [], [], []
        source = source_digest = None
        if source_manifest is not None:
            source, source_digest = read_json(source_manifest)
        for path in cache_paths(cache_manifests):
            report, digest = read_json(path)
            digests.append(digest)
            records = report.get("records")
            if not isinstance(records, list) or not records:
                raise ValueError("expected folder-cache records; use LiberoEmbeddingDataset for windows caches")
            if source_digest is not None and report.get("source_manifest_sha256") != source_digest:
                raise ValueError("cache source_manifest_sha256 does not match source manifest")
            if type(report.get("include_future")) is not bool:
                raise ValueError("cache must declare include_future")
            if report.get("embedding_dtype") != "float32":
                raise ValueError("cache must declare float32 embeddings")
            integer(report.get("frames_per_clip"), "frames_per_clip", 1)
            integer(report.get("embedding_width"), "embedding_width", 1)
            profiles.append({k: report.get(k) for k in
                             ("model_id", "model_revision", "pooling", "preprocessing", "frames_per_clip")})
            for record in records:
                sample_id = text(record.get("sample_id"), "sample_id")
                trajectory = text(record.get("trajectory_id"), "trajectory_id")
                original_split = text(record.get("split"), "split")
                try:
                    fps = float(Fraction(str(record.get("fps"))))
                except (ValueError, ZeroDivisionError, OverflowError) as exc:
                    raise ValueError("cached fps must be positive and finite") from exc
                if not np.isfinite(fps) or fps <= 0:
                    raise ValueError("cached fps must be positive and finite")
                cutoff = integer(record.get("cutoff_frame"), "cutoff_frame")
                ranges = np.asarray(record.get("observed_clip_ranges"))
                if (ranges.ndim != 2 or ranges.shape[1] != 2 or len(ranges) < 1
                        or ranges.dtype.kind not in "iu" or np.any(ranges[:, 0] > ranges[:, 1])
                        or np.any(ranges < 0) or np.any(ranges[:, 1] > cutoff)
                        or ranges[-1, 1] != cutoff
                        or np.any(np.diff(ranges, axis=0) <= 0)):
                    raise ValueError("observed_clip_ranges must be ordered inclusive ranges ending at cutoff")
                if np.any(ranges[:, 1] - ranges[:, 0] + 1 != report["frames_per_clip"]):
                    raise ValueError("observed clip lengths differ from encoder frames_per_clip")
                shape = checked_shapes(record.get("embedding_shape"), "embedding_shape", 2)
                if shape[0] != len(ranges) or shape[1] != report.get("embedding_width"):
                    raise ValueError("embedding_shape differs from clip count or cache width")
                metadata = {"sample_id": sample_id, "trajectory_id": trajectory, "split": original_split,
                            "cutoff_frame": cutoff, "observed_clip_ranges": ranges.copy(), "fps": fps}
                for key in ("task", "camera", "episode_id"):
                    if key in record:
                        metadata[key] = text(record[key], key)
                expected = {"sample_id": sample_id, "cutoff_frame": cutoff, "observed_clip_ranges": ranges}
                if report["include_future"]:
                    bounds = checked_shapes(record.get("future_clip_range"), "future_clip_range", 2)
                    if bounds[0] != cutoff + 1 or bounds[1] < bounds[0]:
                        raise ValueError("future clip must start immediately after cutoff")
                    expected["future_clip_ranges"] = [bounds]
                    metadata["future_clip_ranges"] = np.asarray([bounds], dtype=np.int64)
                    metadata["future_offsets_seconds"] = np.array([(bounds[0] - cutoff) / fps])
                rows.append({"file": payload_path(path.parent, record.get("file")), "metadata": metadata,
                             "expected": expected, "observed_shape": shape,
                             "future_shape": (1, shape[1]) if report["include_future"] else None,
                             "source_hashes": {k: record.get(k) for k in ("observed_sha256", "future_sha256")},
                             "original_split": original_split,
                             "content_ids": {k: record[k] for k in ("observed_sha256", "observed_window_sha256", "latest_clip_sha256") if record.get(k)}})
        if source is not None:
            labels = source.get("records")
            if not isinstance(labels, list):
                raise ValueError("source manifest needs records")
            try:
                inventory = {r["sample_id"]: r for r in labels}
            except (KeyError, TypeError) as exc:
                raise ValueError("source records need sample identities") from exc
            if len(inventory) != len(labels) or len(rows) != len(inventory):
                raise ValueError("source/cache inventory must be an exact unique join")
            for row in rows:
                meta = row["metadata"]
                original = inventory.get(meta["sample_id"], {})
                if (original.get("trajectory_id"), original.get("split")) != (meta["trajectory_id"], meta["split"]):
                    raise ValueError("source/cache sample, trajectory, or split mismatch")
                for key in ("task", "camera", "episode_id"):
                    if key in original:
                        value = text(original[key], key)
                        if key in meta and meta[key] != value:
                            raise ValueError(f"source/cache {key} mismatch")
                        meta[key] = value
                if (original.get("cutoff_frame") != meta["cutoff_frame"]
                        or not np.array_equal(original.get("observed_clip_ranges"), row["expected"]["observed_clip_ranges"])):
                    raise ValueError("source/cache observed timing mismatch")
                for role in ("observed", "future"):
                    actual_hash = row["source_hashes"][f"{role}_sha256"]
                    video = original.get(role)
                    expected_hash = video.get("sha256") if isinstance(video, dict) else None
                    if (role == "observed" or actual_hash is not None) and actual_hash != expected_hash:
                        raise ValueError(f"source/cache {role} hash mismatch")
        self._initialize(rows, profiles, digests, split, split_manifest, target_manifest, require_future)
        if source_digest is not None:
            self.provenance["source_manifest_sha256"] = source_digest

    def _initialize(self, rows, profiles, digests, split, split_manifest, target_manifest, require_future):
        text(split, "requested split")
        if len({json.dumps(p, sort_keys=True) for p in profiles}) != 1:
            raise ValueError("cannot mix encoder revisions, pooling, or clip sampling profiles")
        self.provenance = {"cache_manifest_sha256s": list(digests), "profile": deepcopy(profiles[0])}
        assignments = unit = None
        if split_manifest is not None:
            spec, split_digest = bound_sidecar(split_manifest, digests)
            unit, assignments = spec.get("unit"), spec.get("assignments")
            if unit not in ("trajectory", "episode", "task") or not isinstance(assignments, dict):
                raise ValueError("split sidecar needs unit trajectory/episode/task and assignments")
            key = {"trajectory": "trajectory_id", "episode": "episode_id", "task": "task"}[unit]
            groups = {text(r["metadata"].get(key), key) for r in rows}
            if set(assignments) != groups:
                raise ValueError("split assignments must cover exactly all cached groups")
            for value in assignments.values():
                text(value, "assigned split")
            self.provenance["split_manifest"] = str(Path(split_manifest).resolve())
            self.provenance["split_manifest_sha256"] = split_digest
        seen, files, groups, content, intervals = set(), set(), {}, {}, {}
        for row in rows:
            meta = row["metadata"]
            sample_id = text(meta.get("sample_id"), "sample_id")
            if sample_id in seen or row["file"] in files:
                raise ValueError("duplicate sample ID or aliased cache file")
            seen.add(sample_id)
            files.add(row["file"])
            if assignments is not None:
                meta["split"] = assignments[meta[key]]
            group = text(meta.get("trajectory_id"), "trajectory_id")
            for group_key in ("trajectory_id", "episode_id"):
                if group_key in meta:
                    identity = (group_key, text(meta[group_key], group_key))
                    if groups.setdefault(identity, meta["split"]) != meta["split"]:
                        raise ValueError("one trajectory/episode appears across splits")
            if "episode_interval" in row:
                path, start, end = row["episode_interval"]
                intervals.setdefault(path, set()).add((start, end, meta["split"], group))
            for name, identity in row.get("content_ids", {}).items():
                identity = (name, identity)
                if content.setdefault(identity, meta["split"]) != meta["split"]:
                    raise ValueError("observed content or source video interval appears across splits")
        for entries in intervals.values():
            active = []
            for interval in sorted(entries):
                active = [old for old in active if old[1] >= interval[0] - 1e-6]
                if any(old[2] != interval[2] for old in active):
                    raise ValueError("source video episode intervals overlap across splits")
                active.append(interval)
        if len({r["observed_shape"][1] for r in rows}) != 1:
            raise ValueError("embedding widths differ across cache records")
        targets = {}
        if target_manifest is not None:
            target_spec, target_digest = bound_sidecar(target_manifest, digests)
            self.provenance["target_definition"] = text(target_spec.get("definition"), "target definition")
            self.provenance["target_manifest_sha256"] = target_digest
            self.provenance["target_metadata"] = {k: deepcopy(v) for k, v in target_spec.items() if k != "records"}
            records = target_spec.get("records")
            if not isinstance(records, list):
                raise ValueError("target sidecar needs records")
            shape = None
            for record in records:
                if not isinstance(record, dict):
                    raise ValueError("target records must be objects")
                sid = text(record.get("sample_id"), "target sample_id")
                if sid in targets:
                    raise ValueError("duplicate target sample ID")
                value = np.asarray(record.get("target"))
                if value.dtype.kind not in "bifu":
                    raise ValueError("target must be numeric")
                with np.errstate(over="ignore", invalid="ignore"):
                    value = value.astype(np.float32)
                if value.size == 0 or not np.isfinite(value).all() or (shape is not None and value.shape != shape):
                    raise ValueError("targets must be finite float32 values with consistent shape")
                shape = value.shape
                targets[sid] = value
            if set(targets) != seen:
                raise ValueError("target sidecar must cover exactly all cached sample IDs")
        self._rows = [row for row in rows if row["metadata"]["split"] == split]
        if not self._rows:
            raise ValueError(f"no examples for split {split!r}")
        self._targets, self._require_future = targets, require_future
        shapes = {(r["observed_shape"], r["future_shape"]) for r in self._rows}
        if len(shapes) != 1:
            raise ValueError("mixed embedding shapes/modes in split; use homogeneous contexts and feature widths")
        # Check first payload now; subsequent payloads are checked lazily on CPU.
        self._arrays(self._rows[0])

    def _archive_source(self, row):
        if "payload_sha256" not in row:
            return row["file"]
        payload = row["file"].read_bytes()
        if hashlib.sha256(payload).hexdigest() != row["payload_sha256"]:
            raise ValueError(f"cache payload checksum mismatch: {row['file']}")
        # Decode the exact bytes that were checked.
        return BytesIO(payload)

    def _arrays(self, row):
        try:
            with np.load(self._archive_source(row), allow_pickle=False) as archive:
                for key, expected in row["expected"].items():
                    actual, wanted = archive[key], np.asarray(expected)
                    if (actual.dtype.kind != wanted.dtype.kind or actual.shape != wanted.shape
                            or not np.array_equal(actual, wanted, equal_nan=actual.dtype.kind == "f")):
                        raise ValueError(f"payload {key} differs from source/cache identity or timing")
                for key, expected in (("trajectory_id", row["metadata"]["trajectory_id"]), ("split", row["original_split"])):
                    if key in archive and archive[key].item() != expected:
                        raise ValueError(f"payload {key} differs from original metadata")
                observed = archive["observed_embeddings"]
                if observed.dtype != np.float32 or observed.shape != row["observed_shape"] or not np.isfinite(observed).all():
                    raise ValueError("observed_embeddings must be finite float32 [S,D] matching the manifest")
                result = {"observed_embeddings": observed}
                if row["future_shape"] is not None:
                    future, mask = archive["future_embeddings"], archive["future_mask"]
                    if (future.dtype != np.float32 or future.shape != row["future_shape"] or not np.isfinite(future).all()
                            or mask.dtype != np.bool_ or mask.shape != future.shape[:1]):
                        raise ValueError("future embeddings/mask must match finite float32 [K,D] and bool [K]")
                    if np.any(future[~mask] != 0):
                        raise ValueError("invalid future rows must be zero padding")
                    if self._require_future and not mask.any():
                        raise ValueError("require_future needs at least one valid future target")
                    result.update(future_embeddings=future, future_mask=mask)
                elif any(k in archive for k in ("future_embeddings", "future_mask", "future_clip_ranges")):
                    raise ValueError("unexpected future supervision in an observed-only cache")
        except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
            raise ValueError(f"invalid cache payload {row['file']}: {exc}") from exc
        return result

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError(index)
        row = self._rows[index]
        result = {key: torch.from_numpy(value) for key, value in self._arrays(row).items()}
        result["metadata"] = deepcopy(row["metadata"])
        if self._targets:
            result["target"] = torch.from_numpy(self._targets[row["metadata"]["sample_id"]].copy())
        return result


def embedding_loaders(datasets, *, batch_size, seed=0, num_workers=0):
    """Thin standard DataLoader wrapper: shuffled train, ordered validation/test."""
    integer(batch_size, "batch_size", 1)
    integer(seed, "seed")
    integer(num_workers, "num_workers")
    if len(datasets) != 3:
        raise ValueError("provide train, validation, and test datasets in that order")
    return tuple(DataLoader(dataset, batch_size=batch_size, shuffle=index == 0, drop_last=False,
                            generator=torch.Generator(device="cpu").manual_seed(seed), num_workers=num_workers)
                 for index, dataset in enumerate(datasets))


def make_cached_embedding_loaders(cache_manifests, *, batch_size, seed=0, num_workers=0, **kwargs):
    paths = cache_paths(cache_manifests)
    datasets = [CachedEmbeddingDataset(paths, split=split, **kwargs)
                for split in ("train", "validation", "test")]
    return embedding_loaders(datasets, batch_size=batch_size, seed=seed, num_workers=num_workers)
