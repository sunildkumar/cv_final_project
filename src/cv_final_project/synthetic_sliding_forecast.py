"""Run the four fixed S5 checkpoints over the causal prefixes of one test trajectory."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np

from .synthetic import MotionDataset, positions_at, render_frames
from .synthetic_pilot_playback import _paired_frames, _predictions
from .synthetic_pilot_report import _artifact, _digest, _require, _resolve
from .synthetic_video import (
    CUTOFF_FRAME, FPS, FUTURE_FRAMES, OBSERVED_FRAMES, TARGET_OFFSET,
    _environment, _trajectory_id, paired_motion_config,
)
from .video.encoder import MODEL_ID, MODEL_REVISION, FrozenVJEPAEncoder
from .video.folder_cache import _decoded_sha256, _embeddings


CUTOFFS = tuple(range(CUTOFF_FRAME, OBSERVED_FRAMES + FUTURE_FRAMES - TARGET_OFFSET))
REFERENCE_TOLERANCE_PX = 1e-3


def _select(source):
    config = paired_motion_config(source["config"])
    test = MotionDataset(config, "test")
    records = [row for row in source["records"] if row["split"] == "test"]
    expected = [f"test/{index:06d}" for index in range(len(test))]
    _require([row["sample_id"] for row in records] == expected and expected,
             "test source inventory differs from the generating split")
    speeds = [test.speed_at(index, CUTOFF_FRAME / FPS) for index in range(len(test))]
    index = max(range(len(test)), key=speeds.__getitem__)
    return config, records, index, test[index], speeds[index]


def _selected_models(run_root, source_hash, device):
    import torch
    from .synthetic_single_fit import _ARCHITECTURES, _new_model

    path = run_root / "validation-selections.json"
    selection = json.loads(path.read_bytes())
    _require([binding["model"] for binding in selection] == list(_ARCHITECTURES),
             "expected validation bindings for all four S5 models in order")
    checksum_path = run_root / "validation-selections.sha256"
    checksums = "".join(
        f"{binding[f'{key}_sha256']}  {binding[key]}\n"
        for binding in selection for key in ("fit_report", "checkpoint")
    )
    _require(checksum_path.read_text() == checksums, "selection checksum inventory differs")
    models = {}
    batch_sizes = set()
    for binding in selection:
        name = binding["model"]
        fit_path = _resolve(run_root, binding["fit_report"])
        fit = _artifact(fit_path)
        checkpoint = _resolve(run_root, binding["checkpoint"])
        _require(
            fit_path == run_root / name / "fit/report.json"
            and _digest(fit_path) == binding["fit_report_sha256"]
            and fit["stage"] == "fit" and fit["status"] == "passed"
            and fit["config"]["model"] == name
            and fit["selection"] == {"mode": "min", "monitor": "validation/mean_xy_error_px"}
            and fit["source_manifest_sha256"] == source_hash
            and fit["cache_model_id"] == MODEL_ID and fit["cache_model_revision"] == MODEL_REVISION
            and _resolve(fit_path.parent, fit["selected_checkpoint"]) == checkpoint,
            f"{name} fit report differs from the approved validation selection",
        )
        payload = checkpoint.read_bytes()
        _require(hashlib.sha256(payload).hexdigest() == binding["checkpoint_sha256"]
                 == fit["selected_checkpoint_sha256"], f"{name} checkpoint hash differs")
        state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)["state_dict"]
        _require(state and all(key.startswith("model.") for key in state),
                 f"{name} checkpoint must contain the trained forecasting model")
        model = _new_model(name, fit["model_settings"])
        model.load_state_dict({key.removeprefix("model."): value for key, value in state.items()}, strict=True)
        batch_size = fit["config"]["batch_size"]
        _require(type(batch_size) is int and batch_size > 0, f"{name} has an invalid evaluation batch size")
        batch_sizes.add(batch_size)
        models[name] = model.to(device).eval()
    _require(len(batch_sizes) == 1, "selected models must share the same evaluation batch size")
    return models, batch_sizes.pop(), _digest(path), _digest(checksum_path)


def _load_encoder(device):
    import torch
    from transformers import AutoModel, AutoVideoProcessor

    if device == "cuda:0" and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise ValueError("CUDA inference requires exactly one visible device")
    options = {"revision": MODEL_REVISION, "trust_remote_code": False, "local_files_only": True}
    model = AutoModel.from_pretrained(MODEL_ID, **options)
    processor = AutoVideoProcessor.from_pretrained(MODEL_ID, **options)
    if model.config.frames_per_clip != 64:
        raise ValueError("V-JEPA checkpoint must use 64 real frames per clip")
    return FrozenVJEPAEncoder(model, processor, device, clip_batch_size=2, frames_per_clip=64)


def _rolling_inputs(frames, cutoff):
    # Ranges are absolute and inclusive. Slice before stacking so no future
    # position or frame enters the encoder at the current cutoff.
    ranges = ((cutoff - 72, cutoff - 9), (cutoff - 63, cutoff))
    available = frames[:cutoff + 1]
    clipped = np.stack([available[first:last + 1] for first, last in ranges])
    return [list(bounds) for bounds in ranges], np.ascontiguousarray(clipped.transpose(0, 4, 1, 2, 3))


def _rolling_predictions(encoder, models, frames, width, height, device, batch_size, row_index):
    import torch
    from .synthetic_single_fit import _AUXILIARY

    rows = []
    scale = torch.tensor([width - 1, height - 1], dtype=torch.float32, device=device)
    with torch.inference_mode():
        for cutoff in CUTOFFS:
            ranges, clips = _rolling_inputs(frames, cutoff)
            observed = torch.from_numpy(_embeddings(encoder, clips, width=1024)).to(device)
            # Reproduce the evaluation kernel geometry without bringing other test
            # examples into the forecast. These architectures have no batch coupling.
            observed = observed[None].repeat(batch_size, 1, 1)
            predictions = {}
            for name, model in models.items():
                output = model(observed)
                xy = output[0] if name == _AUXILIARY else output
                _require(xy.shape == (batch_size, 2) and torch.isfinite(xy).all(),
                         f"{name} returned invalid XY at cutoff {cutoff}")
                predictions[name] = (xy[row_index] * scale).tolist()
            rows.append({
                "cutoff_frame": cutoff, "target_frame": cutoff + TARGET_OFFSET,
                "observed_clip_ranges": ranges, "predicted_xy": predictions,
            })
    return rows


def forecast(source_manifest, run_root, device, *, load_encoder=_load_encoder):
    import torch

    source_path = Path(source_manifest).resolve(strict=True)
    run_root = Path(run_root).resolve(strict=True)
    payload = source_path.read_bytes()
    source = json.loads(payload)
    _require(source.get("schema_version") == 1, "expected paired source manifest schema version 1")
    source_hash = hashlib.sha256(payload).hexdigest()
    config, test_records, index, sample, speed = _select(source)
    record = test_records[index]
    _require(record["sample_id"] == sample.sample_id and record["trajectory_id"] == _trajectory_id(sample),
             "selected source trajectory differs from the deterministic generator")
    frames = np.ascontiguousarray(_paired_frames(source_path.parent, record))
    frames_count = OBSERVED_FRAMES + FUTURE_FRAMES
    _require(frames.shape == (frames_count, config.height, config.width, 3),
             "decoded source is missing frames or has different geometry")
    if device == "cuda:0":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    models, configured_batch, binding_hash, checksum_hash = _selected_models(run_root, source_hash, device)
    batch_start = index // configured_batch * configured_batch
    batch_size = min(configured_batch, len(test_records) - batch_start)
    row_index = index - batch_start
    encoder = load_encoder(device)
    previous_mode = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    previous_cudnn_deterministic = torch.backends.cudnn.deterministic
    try:
        if device == "cuda:0":
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.deterministic = True
        predictions = _rolling_predictions(
            encoder, models, frames, config.width, config.height, device, batch_size, row_index,
        )
    finally:
        torch.use_deterministic_algorithms(previous_mode, warn_only=previous_warn_only)
        torch.backends.cudnn.deterministic = previous_cudnn_deterministic

    # Access exact target positions and saved test predictions only after all rolling predictions.
    times = np.arange(frames_count) * config.dt
    positions = positions_at(times, sample.initial_position, sample.initial_velocity, sample.acceleration)
    regenerated = render_frames(positions, config, sample.radius, sample.shape).transpose(0, 2, 3, 1)
    _require(np.array_equal(frames, np.broadcast_to(regenerated, frames.shape)),
             "paired video pixels differ from the deterministic source trajectory")
    _require(np.array_equal(positions[record["target_frame"]], record["target_xy"]),
             "the original +3s target differs from the deterministic source trajectory")
    for row in predictions:
        row["target_xy"] = positions[row["target_frame"]].tolist()
    saved, evidence, cache_hash = _predictions(run_root, source_hash, test_records, [index])
    differences = {
        name: float(np.max(np.abs(np.asarray(predictions[0]["predicted_xy"][name]) - saved[name][0])))
        for name in models
    }
    _require(max(differences.values()) <= REFERENCE_TOLERANCE_PX,
             f"first rolling prediction differs from its saved one-shot evaluation: {differences}")
    return {
        "schema_version": 1,
        "sample_id": sample.sample_id,
        "trajectory_id": record["trajectory_id"],
        "split": "test",
        "fps": FPS, "width": config.width, "height": config.height,
        "source_manifest_sha256": source_hash,
        "source_config": source["config"],
        "source_record": record,
        "model_ids": list(models),
        "selection": {
            "rule": "maximum instantaneous speed at frame 72 over the test split; ties by sample order",
            "candidate_count": len(test_records),
            "cutoff_72_speed_px_per_s": speed,
        },
        "predictions": predictions,
        "frames_xy": positions.tolist(),
        "provenance": {
            "encoder_model_id": MODEL_ID,
            "encoder_revision": MODEL_REVISION,
            "encoder_device": device,
            "encoder_clip_batch_size": 2,
            "encoder_gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES") if device == "cuda:0" else None,
            "predictor_device": device,
            "predictor_configured_batch_size": configured_batch,
            "predictor_effective_batch_size": batch_size,
            "predictor_row_index_in_batch": row_index,
            "predictor_replicates_selected_input": True,
            "predictor_cuda_deterministic": device == "cuda:0",
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "environment": _environment(),
            "torch": str(torch.__version__),
            "torch_cuda": torch.version.cuda,
            "source_pair_matches_generator_pixels": True,
            "decoded_rgb_sha256": _decoded_sha256(frames),
            "decoded_rgb_shape": list(frames.shape),
            "cache_manifest_sha256": cache_hash,
            "validation_binding_sha256": binding_hash,
            "validation_checksum_sha256": checksum_hash,
            "models": evidence,
            "initial_cutoff_max_coordinate_delta_px": differences,
            "initial_cutoff_overall_max_coordinate_delta_px": max(differences.values()),
            "initial_cutoff_reference_tolerance_px": REFERENCE_TOLERANCE_PX,
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    args = parser.parse_args(argv)
    source_root = args.source_manifest.resolve().parent
    output = args.output.resolve()
    if output.is_relative_to(source_root) or output.is_relative_to(args.run_root.resolve()):
        parser.error("output must be outside the source and training artifacts")
    if output.exists():
        parser.error("output already exists")
    report = forecast(args.source_manifest, args.run_root, args.device)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Saved {len(report['predictions'])} cutoffs for {report['sample_id']} to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
