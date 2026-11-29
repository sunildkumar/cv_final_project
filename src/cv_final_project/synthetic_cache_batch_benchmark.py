"""Measure compatible frozen-encoder clip batch sizes on a bounded train slice."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from .video.encoder import FrozenVJEPAEncoder, MODEL_ID, MODEL_REVISION
from .video.folder_cache import _decoded_sha256, _embeddings, _manifest_examples, _read_clips


BATCHES = (1, 2, 4, 8)
RTOL, ATOL = 1e-5, 2e-5
MAX_ABSOLUTE_DIFFERENCE, MIN_COSINE = 1e-4, 0.999999


def load_cached_cuda_encoder(clip_batch_size):
    """Load the previously qualified checkpoint revision from the local cache."""
    import torch
    from transformers import AutoModel, AutoVideoProcessor

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("expected one visible CUDA device")
    opts = dict(revision=MODEL_REVISION, trust_remote_code=False, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL_ID, **opts)
    processor = AutoVideoProcessor.from_pretrained(MODEL_ID, **opts)
    encoder = FrozenVJEPAEncoder(model, processor, "cuda:0", clip_batch_size, model.config.frames_per_clip)
    encoder.model_id, encoder.revision = MODEL_ID, MODEL_REVISION
    if encoder.frames_per_clip != 64:
        raise ValueError("the qualified V-JEPA profile requires exactly 64 frames per clip")
    return encoder


def encode_record_blocks(examples, encoder, *, clip_batch_size, timings=None):
    """Yield each row's payload and identity using the same three clips in order.

    A block holds up to clip_batch_size rows (three clips each), enough for full
    batches even across observed/future and record boundaries. Only the final
    block can leave a short clip batch.
    """
    if type(clip_batch_size) is not int or clip_batch_size < 1:
        raise ValueError("clip_batch_size must be a positive integer")
    encoder.clip_batch_size = clip_batch_size
    examples = list(examples)
    width = None
    for start in range(0, len(examples), clip_batch_size):
        block = examples[start:start + clip_batch_size]
        clips, metadata = [], []
        started = perf_counter()
        for sample in block:
            if len(sample.ranges) != 2 or sample.future is None:
                raise ValueError(f"expected two observed clips and one future target: {sample.sample_id}")
            observed, observed_sha = _read_clips(sample.observed, sample.ranges, encoder.frames_per_clip)
            future_range = (sample.future.frame_offset,
                            sample.future.frame_offset + sample.future.frame_count - 1)
            future, future_sha = _read_clips(sample.future, (future_range,), encoder.frames_per_clip)
            clips.extend((observed, future))
            metadata.append({
                "sample_id": sample.sample_id,
                "trajectory_id": sample.trajectory_id,
                "split": sample.split,
                "observed_sha256": observed_sha,
                "future_sha256": future_sha,
                "observed_window_sha256": _decoded_sha256(observed),
                "latest_clip_sha256": _decoded_sha256(observed[-1]),
                "observed_clip_ranges": [list(pair) for pair in sample.ranges],
                "cutoff_frame": sample.cutoff,
                "fps": str(sample.observed.fps),
                "future_clip_range": list(future_range),
            })
        if timings is not None:
            timings["decode_and_hash_seconds"] += perf_counter() - started
        started = perf_counter()
        values = _embeddings(encoder, np.concatenate(clips), width)
        if timings is not None:
            timings["preprocess_and_encode_seconds"] += perf_counter() - started
        width = values.shape[1]
        for index, (sample, fields) in enumerate(zip(block, metadata, strict=True)):
            first = 3 * index
            observed, future = values[first:first + 2], values[first + 2:first + 3]
            fields["embedding_shape"] = list(observed.shape)
            yield sample, fields, {
                "observed_embeddings": observed,
                "future_embeddings": future,
                "sample_id": np.asarray(sample.sample_id),
                "observed_clip_ranges": np.asarray(sample.ranges, dtype=np.int64),
                "cutoff_frame": np.asarray(sample.cutoff, dtype=np.int64),
                "future_mask": np.ones(1, dtype=np.bool_),
                "future_clip_ranges": np.asarray([fields["future_clip_range"]], dtype=np.int64),
            }


def _publish(path, report):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _numeric(reference_files, candidate_files):
    result = {
        "max_absolute_difference": 0.0,
        "max_relative_l2_difference": 0.0,
        "min_cosine_similarity": 1.0,
        "allclose": True,
    }
    for ref_path, path in zip(reference_files, candidate_files, strict=True):
        with np.load(ref_path, allow_pickle=False) as ref, np.load(path, allow_pickle=False) as value:
            if set(ref.files) != set(value.files):
                raise ValueError(f"reference payload schema differs: {ref_path}")
            for key in value.files:
                a, b = ref[key], value[key]
                if a.dtype != b.dtype or a.shape != b.shape:
                    raise ValueError(f"{key} reference dtype or shape differs: {ref_path}")
                if key not in ("observed_embeddings", "future_embeddings"):
                    if not np.array_equal(a, b):
                        raise ValueError(f"{key} provenance differs: {ref_path}")
                    continue
                if not np.isfinite(a).all() or not np.isfinite(b).all():
                    raise ValueError(f"nonfinite {key}: {ref_path}")
                a, b = a.astype(np.float64), b.astype(np.float64)
                diff = np.linalg.norm(a - b, axis=1)
                norms = np.linalg.norm(a, axis=1)
                norm_b = np.linalg.norm(b, axis=1)
                both_nonzero = (norms > 0) & (norm_b > 0)
                cosine = np.divide(
                    (a * b).sum(axis=1), norms * norm_b,
                    out=np.where((norms == 0) & (norm_b == 0), 1.0, 0.0),
                    where=both_nonzero,
                )
                result["max_absolute_difference"] = max(
                    result["max_absolute_difference"], float(np.abs(a - b).max()),
                )
                result["max_relative_l2_difference"] = max(
                    result["max_relative_l2_difference"],
                    float((diff / np.maximum(norms, 1e-30)).max()),
                )
                result["min_cosine_similarity"] = min(result["min_cosine_similarity"], float(cosine.min()))
                result["allclose"] &= bool(np.allclose(b, a, rtol=RTOL, atol=ATOL))
    result["compatible"] = (
        result["allclose"] and result["max_absolute_difference"] <= MAX_ABSOLUTE_DIFFERENCE
        and result["min_cosine_similarity"] >= MIN_COSINE
    )
    return result


def benchmark(source, output, reference, *, count, batches=BATCHES):
    import torch

    batches = tuple(batches)
    if not batches or batches[0] != 1 or tuple(sorted(set(batches))) != batches or any(
        batch not in BATCHES for batch in batches
    ):
        raise ValueError("batch profiles must be an increasing subset of 1, 2, 4, 8 starting at 1")
    if os.environ.get("CV_CACHE_GPU_INDEX") == "0" and (len(batches) > 2 or count > 9):
        raise ValueError("GPU 0 is limited to a smoke with at most two profiles and nine records")
    if type(count) is not int or not 8 <= count <= 64:
        raise ValueError("benchmark count must be in [8, 64]")
    source, output, reference = (Path(value).resolve() for value in (source, output, reference))
    if output.is_relative_to(source.parent) or output.is_relative_to(reference):
        raise ValueError("benchmark output must be outside the source and reference")
    examples, source_hash = _manifest_examples(source, source.parent, include_future=True)
    train = [(index, sample) for index, sample in enumerate(examples) if sample.split == "train"]
    if len(train) < count + max(batches):
        raise ValueError("need enough disjoint train examples for measurements and warm-up")
    chosen, warmups = train[:count], [sample for _, sample in train[-max(batches):]]
    references = [reference / f"{index:08d}.npz" for index, _ in chosen]
    if not all(file.is_file() for file in references):
        raise ValueError("the legacy batch-1 cache must have each chosen indexed NPZ")
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / "benchmark.json"
    report = {
        "schema_version": 1, "status": "started", "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION, "source_manifest_sha256": source_hash,
        "benchmark_module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "encoder_lock_sha256": hashlib.sha256(Path("encoder-cu128/uv.lock").read_bytes()).hexdigest(),
        "producer_file_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in map(Path, (
                "src/cv_final_project/synthetic_cache_batch_benchmark.py",
                "src/cv_final_project/video/encoder.py",
                "src/cv_final_project/video/folder_cache.py",
            ))
        },
        "requested_clip_batch_sizes": list(batches),
        "sample_ids": [sample.sample_id for _, sample in chosen],
        "warmup_ids": [sample.sample_id for sample in warmups],
        "reference_npz_sha256": {
            f"{i:08d}": hashlib.sha256(p.read_bytes()).hexdigest()
            for (i, _), p in zip(chosen, references, strict=True)
        },
        "tolerances": {
            "rtol": RTOL, "atol": ATOL,
            "max_absolute_difference": MAX_ABSOLUTE_DIFFERENCE,
            "min_cosine_similarity": MIN_COSINE,
        },
        "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
        "torch_cpu_threads": torch.get_num_threads(), "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "execution_identity": {
            name: os.environ.get(f"CV_CACHE_{name.upper()}")
            for name in ("host", "boot_id", "gpu_index", "gpu_uuid", "nvidia_driver", "source_commit", "uv")
        },
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "profiles": [],
    }
    _publish(report_path, report)
    try:
        started = perf_counter()
        encoder = load_cached_cuda_encoder(1)
        report["device_name"] = torch.cuda.get_device_name(0)
        report["model_load_seconds"] = perf_counter() - started
        batch1_files = None
        for batch in batches:
            profile = {"clip_batch_size": batch, "status": "started"}
            report["profiles"].append(profile)
            _publish(report_path, report)
            destination = output / f"batch-{batch}"
            destination.mkdir()
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                for _ in encode_record_blocks(warmups[:batch], encoder, clip_batch_size=batch):
                    pass
                torch.cuda.synchronize()
                started = perf_counter()
                files = []
                phases = dict(
                    decode_and_hash_seconds=0.0, preprocess_and_encode_seconds=0.0,
                    npz_write_seconds=0.0,
                )
                for (global_index, _), (_, _, arrays) in zip(
                    chosen, encode_record_blocks(
                        (sample for _, sample in chosen), encoder, clip_batch_size=batch, timings=phases,
                    ), strict=True,
                ):
                    if arrays["observed_embeddings"].shape != (2, 1024):
                        raise ValueError("benchmark encoder must produce width 1024")
                    path = destination / f"{global_index:08d}.npz"
                    write_start = perf_counter()
                    np.savez_compressed(path, **arrays)
                    phases["npz_write_seconds"] += perf_counter() - write_start
                    files.append(path)
                torch.cuda.synchronize()
                elapsed = perf_counter() - started
                if batch == 1:
                    batch1_files = files
                profile.update(
                    elapsed_seconds=elapsed,
                    examples_per_second=count / elapsed,
                    clips_per_second=(count * 3) / elapsed,
                    phase_seconds=phases,
                    compared_to_previous_batch1=_numeric(references, files),
                    compared_to_current_batch1=_numeric(batch1_files, files),
                )
                profile["status"] = (
                    "compatible" if all(
                        profile[key]["compatible"]
                        for key in ("compared_to_previous_batch1", "compared_to_current_batch1")
                    ) else "incompatible"
                )
            except torch.cuda.OutOfMemoryError:
                profile["status"] = "out_of_memory"
            profile["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
            profile["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved()
            _publish(report_path, report)
            if batch == 1 and profile["status"] != "compatible":
                raise ValueError("new batch-1 profile must match the previously written payloads")
            if profile["status"] == "out_of_memory":
                gc.collect()
                torch.cuda.empty_cache()
        compatible = [row for row in report["profiles"] if row["status"] == "compatible"]
        report["fastest_compatible_clip_batch_size"] = max(
            compatible, key=lambda row: row["examples_per_second"],
        )["clip_batch_size"]
        report["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        _publish(report_path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference-npz-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=25)
    parser.add_argument("--batches", type=int, nargs="+", default=BATCHES)
    args = parser.parse_args(argv)
    report = benchmark(args.source_manifest, args.output, args.reference_npz_dir,
                       count=args.count, batches=args.batches)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
