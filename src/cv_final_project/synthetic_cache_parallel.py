"""Recover, compute, and merge independently verified parts of the pilot cache."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from zipfile import BadZipFile, ZipFile
from zlib import error as CompressionError

import numpy as np

from .synthetic_cache_pilot import _publish, _source
from .video.encoder import MODEL_ID, MODEL_REVISION
from .video.folder_cache import (
    _check_video_role, _decoded_sha256, _manifest_examples, _package_versions,
    _read_clips, _sha256,
)

LEGACY_COMMIT = "f016d89e063ffbb2ad1ece336fe0de40e5bd5474"
PROFILE = {
    "schema_version": 1,
    "model_id": MODEL_ID,
    "model_revision": MODEL_REVISION,
    "frames_per_clip": 64,
    "preprocessing": "decoded RGB, selected real frames, checkpoint spatial preprocessing",
    "pooling": "encoder token mean per clip",
    "embedding_dtype": "float32",
    "embedding_width": 1024,
    "include_future": True,
}
ARRAY_KEYS = {
    "sample_id", "observed_embeddings", "observed_clip_ranges", "cutoff_frame",
    "future_embeddings", "future_mask", "future_clip_ranges",
}


def _source_records(source, expected_sha):
    source = Path(source).resolve(strict=True)
    if _source(source) != expected_sha:
        raise ValueError("source manifest differs from the approved digest")
    examples, digest = _manifest_examples(source, source.parent, include_future=True)
    if digest != expected_sha:
        raise ValueError("source manifest changed while loading")
    for sample in examples:
        if (sample.ranges != ((0, 63), (9, 72)) or sample.cutoff != 72
                or sample.future.frame_offset != 73 or sample.future.frame_count != 64
                or sample.observed.fps != 9 or sample.observed.width != 80
                or sample.observed.height != 80):
            raise ValueError(f"unexpected pilot clip timing: {sample.sample_id}")
    return source, examples


def _require(values, expected, label):
    for key, value in expected.items():
        if values.get(key) != value:
            raise ValueError(f"{label} {key} does not match the approved run")


def _fresh(root, source, *inputs):
    root = Path(root).resolve()
    if any(root.is_relative_to(path.resolve()) for path in (source.parent, *inputs)):
        raise ValueError("output must be outside the immutable source and input roots")
    root.mkdir(parents=False, exist_ok=False)
    embeddings = root / "embeddings"
    embeddings.mkdir()
    return embeddings


def _commit(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError("expected an exact producer Git commit")
    return value


def _expected_row(source, sample, index):
    return {
        "sample_id": sample.sample_id,
        "trajectory_id": sample.trajectory_id,
        "split": sample.split,
        "file": f"{index:08d}.npz",
        "observed_path": sample.observed.path.relative_to(source.parent).as_posix(),
        "observed_sha256": sample.observed.sha256,
        "future_sha256": sample.future.sha256,
        "observed_clip_ranges": [list(pair) for pair in sample.ranges],
        "cutoff_frame": sample.cutoff,
        "fps": str(sample.observed.fps),
        "future_clip_range": [73, 136],
        "embedding_shape": [2, 1024],
    }


def _validate_arrays(arrays, row):
    keys = getattr(arrays, "files", arrays)
    if len(keys) != len(ARRAY_KEYS) or set(keys) != ARRAY_KEYS:
        raise ValueError(f"incorrect NPZ fields: {row['sample_id']}")
    sample_id = arrays["sample_id"]
    if sample_id.shape != () or sample_id.dtype.kind != "U" or sample_id.item() != row["sample_id"]:
        raise ValueError(f"incorrect NPZ sample ID: {row['sample_id']}")
    for key, expected in {
        "observed_clip_ranges": np.asarray(row["observed_clip_ranges"], dtype=np.int64),
        "cutoff_frame": np.asarray(row["cutoff_frame"], dtype=np.int64),
        "future_clip_ranges": np.asarray([row["future_clip_range"]], dtype=np.int64),
        "future_mask": np.ones(1, dtype=np.bool_),
    }.items():
        if arrays[key].dtype != expected.dtype or not np.array_equal(arrays[key], expected):
            raise ValueError(f"incorrect NPZ {key}: {row['sample_id']}")
    for key, shape in (("observed_embeddings", (2, 1024)), ("future_embeddings", (1, 1024))):
        value = arrays[key]
        if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"incorrect NPZ {key}: {row['sample_id']}")


def _validate_file(path, row):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"NPZ must be a regular file: {path}")
    with np.load(path, allow_pickle=False) as archive:
        _validate_arrays(archive, row)


def _stamp(path, row):
    return {**row, "archive_sha256": _sha256(path)}


def _part_report(output, rows, mode, expected_sha, identity, start, **extra):
    splits = Counter(row["split"] for row in rows)
    manifest = output / "manifest.json"
    _publish(manifest, {
        **PROFILE,
        "source_manifest_sha256": expected_sha,
        "device": "cuda:0",
        "packages": extra.get("embedding_packages"),
        "partial_cache": {"mode": mode, "count": len(rows)},
        "records": rows,
    })
    report = {
        **identity, **extra, **PROFILE, "mode": mode, "status": "complete",
        "examples": len(rows), "split_counts": dict(splits),
        "source_manifest_sha256": expected_sha, "cache_manifest_sha256": _sha256(manifest),
        "processing_seconds": time.perf_counter() - start,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    _publish(output.parent / "cache-pilot.json", report)
    return report


def _legacy_prefix(directory, examples):
    archives = sorted(directory.glob("*.npz"))
    if not archives or len(archives) > len(examples):
        raise ValueError("legacy cache has an empty or oversized archive inventory")
    for index, path in enumerate(archives):
        if path.name != f"{index:08d}.npz" or path.is_symlink() or not path.is_file():
            raise ValueError(f"legacy cache is not an exact regular-file prefix: {path}")
    terminal = archives[-1]
    reason = _incomplete_zip_reason(terminal)
    dropped = None
    if reason is not None:
        archives.pop()
        dropped = {"name": terminal.name, "sha256": _sha256(terminal), "reason": reason}
    if not archives:
        raise ValueError("legacy cache has no completed archives")
    return archives, dropped


def _incomplete_zip_reason(path):
    """Distinguish an in-flight terminal write from invalid embedding contents."""
    try:
        with ZipFile(path) as archive:
            expected = {f"{key}.npy" for key in ARRAY_KEYS}
            if missing := expected - set(archive.namelist()):
                return f"missing NPZ members: {', '.join(sorted(missing))}"
            if corrupt := archive.testzip():
                return f"invalid ZIP member CRC: {corrupt}"
    except (BadZipFile, EOFError, CompressionError) as exc:
        return f"incomplete ZIP: {exc}"
    return None


def recover(source, legacy_root, root, expected_sha):
    """Copy complete files from the stopped legacy writer without encoding again."""
    start = time.perf_counter()
    source, examples = _source_records(source, expected_sha)
    legacy_root = Path(legacy_root).resolve(strict=True)
    evidence = legacy_root / "cache-pilot.json"
    prior = json.loads(evidence.read_text())
    _require(prior, {
        "mode": "full", "source_commit": LEGACY_COMMIT, "source_manifest_sha256": expected_sha,
        "model_revision": MODEL_REVISION, "clip_batch_size": 1, "include_future": True,
    }, "legacy report")
    if prior.get("status") not in {"started", "failed"}:
        raise ValueError("legacy writer did not leave interrupted full-run evidence")
    directory = legacy_root / "embeddings"
    if (directory / "manifest.json").exists():
        raise ValueError("legacy cache already has a manifest")
    archives, dropped = _legacy_prefix(directory, examples)
    output = _fresh(root, source, legacy_root)
    rows = []
    for index, path in enumerate(archives):
        sample = examples[index]
        row = _expected_row(source, sample, index)
        target = output / path.name
        shutil.copyfile(path, target)
        _validate_file(target, row)
        clips, _ = _read_clips(sample.observed, sample.ranges, PROFILE["frames_per_clip"])
        _read_clips(sample.future, ((73, 136),), PROFILE["frames_per_clip"])
        row.update(observed_window_sha256=_decoded_sha256(clips),
                   latest_clip_sha256=_decoded_sha256(clips[-1]))
        rows.append(_stamp(target, row))
    identity = {key: prior[key] for key in (
        "gpu_uuid", "boot_id", "source_commit", "host", "encoder_lock_sha256",
        "nvidia_driver", "python", "python_executable", "torch", "torchvision", "transformers",
        "cuda_runtime", "uv",
    )}
    return _part_report(output, rows, "recovery", expected_sha, identity, start,
                        legacy_report_sha256=_sha256(evidence),
                        ignored_terminal_archive=dropped["name"] if dropped else None,
                        ignored_terminal_archive_evidence=dropped,
                        clip_batch_size=1)


def shard(source, root, expected_sha, first, stop, split, batch_size, load_encoder, identity):
    """Encode a bounded global half-open range using the reviewed grouped encoder."""
    from .synthetic_cache_batch_benchmark import encode_record_blocks

    started = time.perf_counter()
    source, examples = _source_records(source, expected_sha)
    if not 0 <= first < stop <= len(examples) or batch_size not in (1, 2, 4, 8):
        raise ValueError("invalid shard range or clip batch size")
    selected = [(index, sample) for index, sample in enumerate(examples[first:stop], first)
                if split is None or sample.split == split]
    if not selected:
        raise ValueError("shard does not select any examples")
    output = _fresh(root, source)
    encoder = load_encoder()
    encoder_profile = {"model_id": MODEL_ID, "revision": MODEL_REVISION,
                       "frames_per_clip": 64, "clip_batch_size": batch_size}
    _require({key: getattr(encoder, key, None) for key in encoder_profile}, encoder_profile, "encoder")
    rows = []
    blocks = encode_record_blocks([sample for _, sample in selected], encoder, clip_batch_size=batch_size)
    for (index, expected_sample), (sample, fields, arrays) in zip(selected, blocks, strict=True):
        if sample != expected_sample:
            raise ValueError("encoder yielded examples out of source order")
        row = {**fields, **_expected_row(source, sample, index)}
        path = output / row["file"]
        _validate_arrays(arrays, row)
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        rows.append(_stamp(path, row))
    return _part_report(output, rows, "shard", expected_sha, identity, started,
                        clip_batch_size=batch_size, selection={"start": first, "stop": stop, "split": split},
                        embedding_packages=_package_versions())


def _read_part(part, expected_sha, producer, boot_id):
    manifest = part / "embeddings/manifest.json"
    report_path = part / "cache-pilot.json"
    report = json.loads(report_path.read_text())
    data = json.loads(manifest.read_text())
    mode = report.get("mode")
    if mode not in {"recovery", "shard"}:
        raise ValueError(f"expected a recovery or shard part: {part}")
    _require(report, {**PROFILE, "status": "complete", "source_manifest_sha256": expected_sha,
                      "cache_manifest_sha256": _sha256(manifest), "boot_id": boot_id,
                      "source_commit": LEGACY_COMMIT if mode == "recovery" else producer}, str(part))
    records = data["records"]
    _require(data, {**PROFILE, "source_manifest_sha256": expected_sha,
                    "partial_cache": {"mode": mode, "count": len(records)}}, str(manifest))
    _require(report, {"examples": len(records),
                      "split_counts": dict(Counter(row["split"] for row in records))}, str(part))
    return records, report, _sha256(report_path)


def _digest(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def finalize(source, root, parts, expected_sha, producer, boot_id, lead_gpu_uuid):
    """Merge exactly one archive for every source record and audit global leakage."""
    started = time.perf_counter()
    source, examples = _source_records(source, expected_sha)
    _commit(producer)
    parts = [Path(part).resolve(strict=True) for part in parts]
    expected = {sample.sample_id: _expected_row(source, sample, index)
                for index, sample in enumerate(examples)}
    records, provenance, devices, workers, roles = {}, [], set(), set(), {}
    runtime_profiles = []
    windows, latest_clips, package_inventory = {}, {}, []
    for part in parts:
        rows, report, evidence_sha = _read_part(part, expected_sha, producer, boot_id)
        uuid = report.get("gpu_uuid")
        if not isinstance(uuid, str) or not uuid.startswith("GPU-"):
            raise ValueError(f"part lacks GPU provenance: {part}")
        devices.add(uuid)
        if report["mode"] == "shard":
            workers.add(uuid)
            package_inventory.append(report["embedding_packages"])
        elif uuid != lead_gpu_uuid:
            raise ValueError("legacy part was not produced on the lead GPU")
        runtime_profiles.append({key: report[key] for key in (
            "host", "encoder_lock_sha256", "nvidia_driver", "torch", "torchvision",
            "transformers", "cuda_runtime",
        )})
        provenance.append({
            "part": str(part), "report_sha256": evidence_sha,
            **{key: report[key] for key in ("mode", "gpu_uuid", "boot_id", "source_commit",
                                            "examples", "clip_batch_size", "cache_manifest_sha256",
                                            "host", "encoder_lock_sha256")},
        })
        for row in rows:
            sample_id = row["sample_id"]
            if sample_id not in expected or sample_id in records:
                raise ValueError(f"unexpected or duplicated sample ID: {sample_id}")
            _require(row, expected[sample_id], sample_id)
            for role in ("observed", "future"):
                _check_video_role(roles, row[f"{role}_sha256"], role, sample_id)
            for key, seen in (("observed_window_sha256", windows), ("latest_clip_sha256", latest_clips)):
                digest = row.get(key)
                if not _digest(digest) or seen.setdefault(digest, row["split"]) != row["split"]:
                    raise ValueError(f"invalid or cross-split duplicate {key}: {sample_id}")
            if not _digest(row.get("archive_sha256")):
                raise ValueError(f"missing NPZ digest: {sample_id}")
            records[sample_id] = (part / "embeddings" / row["file"], row)
    missing = expected.keys() - records.keys()
    if missing:
        raise ValueError(f"cache lacks {len(missing)} source samples")
    if lead_gpu_uuid not in workers or len(workers) != 2:
        raise ValueError("expected completed current shards from the lead and secondary GPUs")
    if any(profile != runtime_profiles[0] for profile in runtime_profiles):
        raise ValueError("embedding worker runtime profiles differ")
    if any(packages != package_inventory[0] for packages in package_inventory):
        raise ValueError("shard encoder package versions differ")
    output = _fresh(root, source, *parts)
    rows = []
    for sample_id in expected:
        archive, row = records[sample_id]
        if archive.is_symlink() or not archive.is_file() or _sha256(archive) != row["archive_sha256"]:
            raise ValueError(f"NPZ differs from completed part: {sample_id}")
        target = output / row["file"]
        shutil.copyfile(archive, target)
        _validate_file(target, row)
        if _sha256(target) != row["archive_sha256"]:
            raise ValueError(f"NPZ changed during merge: {sample_id}")
        rows.append(row)
    manifest = output / "manifest.json"
    _publish(manifest, {**PROFILE, "source_manifest_sha256": expected_sha, "device": "cuda:0",
                        "packages": package_inventory[0], "records": rows})
    report = {
        **PROFILE, "mode": "full", "status": "complete", "gpu_uuid": lead_gpu_uuid,
        "gpu_uuid_role": "lead_device_for_campaign_handoff",
        "gpu_uuids": sorted(devices), "worker_gpu_uuids": sorted(workers), "boot_id": boot_id,
        "source_commit": producer, "parts": provenance, "runtime_profile": runtime_profiles[0],
        "source_manifest_sha256": expected_sha, "cache_manifest_sha256": _sha256(manifest),
        "examples": len(rows), "split_counts": dict(Counter(row["split"] for row in rows)),
        "processing_seconds": time.perf_counter() - started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    _publish(output.parent / "cache-pilot.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    recovery = commands.add_parser("recover")
    recovery.add_argument("source", type=Path)
    recovery.add_argument("legacy_root", type=Path)
    recovery.add_argument("output", type=Path)
    worker = commands.add_parser("shard")
    worker.add_argument("source", type=Path)
    worker.add_argument("output", type=Path)
    worker.add_argument("--start", type=int, required=True)
    worker.add_argument("--stop", type=int, required=True)
    worker.add_argument("--split", choices=("train", "validation", "test"))
    worker.add_argument("--device", choices=("cuda:0",), default="cuda:0")
    worker.add_argument("--clip-batch-size", type=int, choices=(1, 2, 4, 8), required=True)
    merge = commands.add_parser("finalize")
    merge.add_argument("source", type=Path)
    merge.add_argument("output", type=Path)
    merge.add_argument("parts", type=Path, nargs="+")
    merge.add_argument("--lead-gpu-uuid", required=True)
    for command in (recovery, worker, merge):
        command.add_argument("--expected-source-sha256", required=True)
    args = parser.parse_args(argv)
    if args.command == "recover":
        report = recover(args.source, args.legacy_root, args.output, args.expected_source_sha256)
    elif args.command == "shard":
        import platform
        import torch
        from .synthetic_cache_batch_benchmark import load_cached_cuda_encoder

        identity = {key: os.environ[f"CV_CACHE_{key.upper()}"] for key in (
            "gpu_uuid", "boot_id", "source_commit", "host", "nvidia_driver", "uv")}
        _commit(identity["source_commit"])
        if (os.environ.get("CUDA_VISIBLE_DEVICES") != identity["gpu_uuid"]
                or torch.cuda.device_count() != 1):
            raise ValueError("worker must use exactly one reserved physical GPU")
        packages = _package_versions()
        identity.update(
            encoder_lock_sha256=_sha256(Path("encoder-cu128/uv.lock")),
            python=platform.python_version(), python_executable=sys.executable,
            torch=str(torch.__version__), torchvision=packages["torchvision"],
            transformers=packages["transformers"], cuda_runtime=torch.version.cuda,
        )
        report = shard(
            args.source, args.output, args.expected_source_sha256, args.start, args.stop,
            args.split, args.clip_batch_size, lambda: load_cached_cuda_encoder(args.clip_batch_size),
            identity,
        )
    else:
        producer = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        report = finalize(args.source, args.output, args.parts, args.expected_source_sha256,
                          producer, boot_id, args.lead_gpu_uuid)
    print(json.dumps({key: report[key] for key in ("mode", "status", "examples", "split_counts")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
