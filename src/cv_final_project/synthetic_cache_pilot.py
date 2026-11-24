"""Bounded throughput measurement and full S5a cache generation."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

from .video.encoder import MODEL_ID, MODEL_REVISION, FrozenVJEPAEncoder
from .video.folder_cache import cache_video_folder


PILOT_SPLITS = {"train": 5000, "validation": 2500, "test": 2500}
BENCHMARK_COUNT = 24
WARMUP_COUNT = 1
PROFILE = {"model_revision": MODEL_REVISION, "clip_batch_size": 1, "include_future": True}


def _json(path):
    return json.loads(path.read_text())


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _publish(path, record):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(record, indent=2) + "\n")
    pending.replace(path)


def _matches(report, expected, kind):
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f"{kind} {key} does not match the requested run")


def _source(source):
    payload = source.read_bytes()
    manifest = json.loads(payload)
    if manifest.get("schema_version") != 1:
        raise ValueError("the pilot requires source schema version 1")
    counts = Counter(row["split"] for row in manifest["records"])
    if counts != PILOT_SPLITS:
        raise ValueError(f"the pilot requires split counts {PILOT_SPLITS}, got {dict(counts)}")
    config = manifest["config"]
    if not (
        config.get("width") == config.get("height") == 80
        and config.get("acceleration_min") == 0.05 and config.get("acceleration_max") == 0.15
        and config.get("context_frames") == 73 and config.get("dt") == 1 / 9
        and config.get("horizons") == [27, 64]
        and {split["name"]: (split["speed_min"], split["speed_max"]) for split in config["splits"]}
        == {split: (1.0, 2.0) for split in PILOT_SPLITS}
    ):
        raise ValueError("source manifest does not describe the acceleration pilot profile")
    return hashlib.sha256(payload).hexdigest()


def _benchmark_evidence(path, identity):
    report = _json(path)
    _matches(report, {**identity, "mode": "benchmark", "status": "complete",
                      "examples": BENCHMARK_COUNT}, "benchmark")
    if not math.isfinite(report["estimated_full_record_seconds"]) or report["estimated_full_record_seconds"] <= 0:
        raise ValueError("expected a positive finite benchmark estimate")
    cache_path = path.parent / "embeddings/manifest.json"
    if report["cache_manifest_sha256"] != _digest(cache_path):
        raise ValueError("benchmark cache manifest hash differs from its report")
    _matches(_json(cache_path)["partial_benchmark"], {
        "split": "train", "offset": WARMUP_COUNT, "count": BENCHMARK_COUNT,
        "record_processing_seconds": report["record_processing_seconds"],
    }, "benchmark cache selection")


def run_pilot_cache(mode, source, output, qualification, identity, load_encoder, *, benchmark=None):
    """Run or verify one stage. ``load_encoder`` is injectable for CPU tests."""
    if mode not in {"benchmark", "full"} or (mode == "full") != (benchmark is not None):
        raise ValueError("full mode requires benchmark evidence; benchmark mode takes none")
    source, output, qualification = (Path(path).resolve() for path in (source, output, qualification))
    if output.is_relative_to(source.parent):
        raise ValueError("output must be outside the source dataset")
    run_path = output / "cache-pilot.json"
    with run_path.open("x", encoding="utf-8"):
        pass
    report = {**identity, **PROFILE, "mode": mode, "status": "started",
              "started_utc": datetime.now(timezone.utc).isoformat()}
    started = time.perf_counter()
    _publish(run_path, report)
    try:
        source_sha = _source(source)
        report["source_manifest_sha256"] = source_sha
        qual_identity = {
            key: identity[key] for key in (
                "host", "boot_id", "gpu_uuid", "nvidia_driver", "encoder_lock_sha256",
                "uv", "python", "python_executable", "torch", "torchvision", "transformers", "cuda_runtime",
            )
        }
        _matches(_json(qualification), {**qual_identity, "model_revision": MODEL_REVISION,
                                         "examples": dict.fromkeys(PILOT_SPLITS, 1)}, "qualification")
        report["qualification_sha256"] = _digest(qualification)
        if benchmark is not None:
            benchmark = Path(benchmark)
            _benchmark_evidence(benchmark, {**identity, **PROFILE,
                                             "source_manifest_sha256": source_sha,
                                             "qualification_sha256": report["qualification_sha256"]})
            report["benchmark_sha256"] = _digest(benchmark)

        load_start = time.perf_counter()
        encoder = load_encoder()
        report["model_load_seconds"] = time.perf_counter() - load_start
        kwargs = {"source_manifest": source, "include_future": True}
        selection = {}
        if mode == "benchmark":
            warm = cache_video_folder(source.parent, output / "warmup", encoder,
                                      **kwargs, benchmark_train_count=WARMUP_COUNT)
            if warm["source_manifest_sha256"] != source_sha:
                raise ValueError("source manifest changed during warm-up")
            selection = {"benchmark_train_count": BENCHMARK_COUNT,
                         "benchmark_train_offset": WARMUP_COUNT}
        _publish(run_path, report)

        cache = cache_video_folder(source.parent, output / "embeddings", encoder,
                                   **kwargs, **selection)
        _matches(cache, {"source_manifest_sha256": source_sha, "embedding_width": 1024,
                         "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
                         "include_future": True}, "cache manifest")
        splits = Counter(row["split"] for row in cache["records"])
        expected = {"train": BENCHMARK_COUNT} if mode == "benchmark" else PILOT_SPLITS
        if splits != expected:
            raise ValueError(f"unexpected cache split counts: {dict(splits)}")
        report.update(examples=sum(splits.values()), split_counts=dict(splits),
                      cache_manifest_sha256=_digest(output / "embeddings/manifest.json"))
        if mode == "benchmark":
            seconds = cache["partial_benchmark"]["record_processing_seconds"]
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("expected positive finite record-processing time")
            report.update(warmup_examples=WARMUP_COUNT, record_processing_seconds=seconds,
                          examples_per_second=BENCHMARK_COUNT / seconds,
                          estimated_full_record_seconds=sum(PILOT_SPLITS.values()) * seconds / BENCHMARK_COUNT)
        report["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        report["elapsed_seconds_including_model_load"] = time.perf_counter() - started
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _publish(run_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("benchmark", "full"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("qualification", type=Path)
    parser.add_argument("benchmark", nargs="?", type=Path)
    args = parser.parse_args()

    import torch

    identity = {key: os.environ[f"CV_CACHE_{key.upper()}"] for key in (
        "host", "boot_id", "gpu_uuid", "nvidia_driver", "source_commit", "uv",
    )}
    identity.update(encoder_lock_sha256=_digest(Path("encoder-cu128/uv.lock")),
                    python=platform.python_version(), python_executable=sys.executable,
                    torch=torch.__version__, torchvision=version("torchvision"),
                    transformers=version("transformers"), cuda_runtime=torch.version.cuda)

    def load_encoder():
        if torch.cuda.device_count() != 1:
            raise RuntimeError("expected exactly one visible CUDA device")
        return FrozenVJEPAEncoder.from_pretrained(
            model_id=MODEL_ID, revision=MODEL_REVISION, device="cuda:0", clip_batch_size=1)

    report = run_pilot_cache(args.mode, args.source, args.output, args.qualification,
                             identity, load_encoder, benchmark=args.benchmark)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
