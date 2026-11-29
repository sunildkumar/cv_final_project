"""Run the four fixed S5 checkpoints over the causal prefixes of one test trajectory."""

import argparse
import hashlib
import io
import json
import os
import re
from pathlib import Path

import numpy as np

from .synthetic import MotionDataset, positions_at, render_frames
from .synthetic_pilot_playback import _paired_frames, _predictions
from .synthetic_pilot_report import _artifact, _check_order, _digest, _require, _resolve, _target
from .synthetic_video import (
    CUTOFF_FRAME, FPS, FUTURE_FRAMES, OBSERVED_FRAMES, TARGET_OFFSET,
    _environment, _trajectory_id, paired_motion_config,
)
from .video.encoder import MODEL_ID, MODEL_REVISION, FrozenVJEPAEncoder
from .video.folder_cache import _decoded_sha256, _embeddings


CUTOFFS = tuple(range(CUTOFF_FRAME, OBSERVED_FRAMES + FUTURE_FRAMES - TARGET_OFFSET))
REFERENCE_TOLERANCE_PX = 1e-3
_EMBEDDING_RTOL, _EMBEDDING_ATOL = 1e-5, 2e-5


def _select(source, sample_id):
    config = paired_motion_config(source["config"])
    test = MotionDataset(config, "test")
    records = [row for row in source["records"] if row["split"] == "test"]
    expected = [f"test/{index:06d}" for index in range(len(test))]
    _require([row["sample_id"] for row in records] == expected and expected,
             "test source inventory differs from the generating split")
    if sample_id is None:
        rule = "maximum instantaneous speed at frame 72 over the test split; ties by sample order"
        index = max(range(len(test)), key=lambda item: test.speed_at(item, CUTOFF_FRAME / FPS))
    else:
        _require(sample_id in expected, f"sample is not in the test split: {sample_id}")
        rule = "explicit sample ID from the test split"
        index = expected.index(sample_id)
    return config, records, index, test[index], {
        "rule": rule, "candidate_count": len(test),
        "cutoff_72_speed_px_per_s": test.speed_at(index, CUTOFF_FRAME / FPS),
    }


def _legacy_binding(run_root):
    path = run_root / "validation-selections.json"
    payload = path.read_bytes()
    bindings = json.loads(payload)
    checksum_path = run_root / "validation-selections.sha256"
    checksums = "".join(
        f"{binding[f'{key}_sha256']}  {binding[key]}\n"
        for binding in bindings for key in ("fit_report", "checkpoint")
    )
    _require(checksum_path.read_text() == checksums, "selection checksum inventory differs")
    return bindings, hashlib.sha256(payload).hexdigest(), _digest(checksum_path)


def _frozen_binding(path, expected_sha, test_root, source_hash):
    payload = path.read_bytes()
    _require(re.fullmatch(r"[0-9a-f]{64}", expected_sha or "") is not None
             and hashlib.sha256(payload).hexdigest() == expected_sha, "frozen selection hash differs")
    selection = json.loads(payload)
    _require(selection.get("schema_version") == 1 and selection["status"] == "passed"
             and selection["source_manifest_sha256"] == source_hash,
             "frozen selection does not bind the requested source")
    _require(_digest(test_root / "frozen-selection.json") == expected_sha,
             "test launch did not use the pinned frozen selection")
    candidates = selection["candidates"]
    winners = selection["winners"]
    _require(all(winner in candidates and re.fullmatch(r"[a-z][a-z0-9-]*", winner["variant"])
                 for winner in winners), "selection winners differ from the frozen candidate rows")
    return selection


def _selected_models(fit_root, bindings, source_hash, device, selection=None):
    import torch
    from .synthetic_single_fit import _ARCHITECTURES, _new_model

    _require([binding["model"] for binding in bindings] == list(_ARCHITECTURES),
             "expected validation bindings for all four S5 models in order")
    models = {}
    fits = {}
    batch_sizes = set()
    for binding in bindings:
        name = binding["model"]
        fit_path = _resolve(fit_root, binding["fit_report"])
        fit = _artifact(fit_path)
        checkpoint = _resolve(fit_root, binding["checkpoint"])
        directory = fit_root / name
        if selection is not None:
            directory /= binding["variant"]
            _require(
                fit["cache_manifest_sha256"] == selection["cache_manifest_sha256"]
                and all(fit["config"][key] == binding[key] for key in ("width", "depth"))
                and fit["parameter_count"] == binding["parameter_count"]
                and fit["optimizer_steps"] == binding["optimizer_steps"],
                f"{name} fit disagrees with the frozen model capacity or cache",
            )
        _require(
            fit_path == directory / "fit/report.json"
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
        fits[name] = fit
    _require(len(batch_sizes) == 1, "selected models must share the same evaluation batch size")
    return models, fits, batch_sizes.pop()


def _cached_observed(path, selection, record, clips):
    payload = path.read_bytes()
    _require(hashlib.sha256(payload).hexdigest() == selection["cache_manifest_sha256"],
             "cache manifest differs from the frozen selection")
    cache = json.loads(payload)
    expected = {
        "schema_version": 1, "source_manifest_sha256": selection["source_manifest_sha256"],
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION, "frames_per_clip": 64,
        "embedding_width": 1024, "embedding_dtype": "float32", "include_future": True,
    }
    _require(all(cache.get(key) == value for key, value in expected.items())
             and not {"partial_cache", "partial_benchmark"} & cache.keys(),
             "cache manifest does not describe the full V-JEPA profile")
    matches = [row for row in cache["records"] if row["sample_id"] == record["sample_id"]]
    _require(len(matches) == 1, "cache must have exactly one record for the selected sample")
    row = matches[0]
    _require(all(row[key] == record[key] for key in ("split", "trajectory_id", "cutoff_frame", "observed_clip_ranges"))
             and all(row[f"{key}_sha256"] == record[key]["sha256"] for key in ("observed", "future"))
             and row["observed_window_sha256"] == _decoded_sha256(clips)
             and row["latest_clip_sha256"] == _decoded_sha256(clips[-1]),
             "selected cache record differs from the decoded source and clip timing")
    archive = _resolve(path.parent, row["file"]).read_bytes()
    archive_hash = hashlib.sha256(archive).hexdigest()
    _require(archive_hash == row["archive_sha256"], "selected NPZ hash differs from the cache manifest")
    with np.load(io.BytesIO(archive), allow_pickle=False) as saved:
        _require(all(np.array_equal(saved[key], record[key])
                     for key in ("sample_id", "cutoff_frame", "observed_clip_ranges")),
                 "selected NPZ identity or timing differs from the source")
        observed = saved["observed_embeddings"]
        _require(observed.dtype == np.float32 and observed.shape == (2, 1024) and np.isfinite(observed).all(),
                 "selected NPZ observed embeddings must be finite float32 [2,1024]")
    return observed, archive_hash


def _frozen_reference(test_root, selection, fits, test_records, index):
    saved, evidence = {}, {}
    raw = test_records[index]
    for binding in selection["winners"]:
        name = binding["model"]
        fit = fits[name]
        directory = _resolve(test_root, f"{name}/test")
        path = directory / "report.json"
        test = _artifact(path)
        expected = {
            "stage": "test", "status": "passed", "fit_report_sha256": binding["fit_report_sha256"],
            "cache_model_id": MODEL_ID, "cache_model_revision": MODEL_REVISION,
            "cache_manifest_sha256": selection["cache_manifest_sha256"],
            "source_manifest_sha256": selection["source_manifest_sha256"], "config": fit["config"],
            "model_settings": fit["model_settings"], "selection": fit["selection"],
            "selected_checkpoint": fit["selected_checkpoint"],
            "selected_checkpoint_sha256": binding["checkpoint_sha256"],
            "parameter_count": binding["parameter_count"],
        }
        _require(all(test.get(key) == value for key, value in expected.items())
                 and test["test_metrics"]["sample_count"] == len(test_records),
                 f"{name} saved test report disagrees with the frozen validation checkpoint or data")
        predictions_path = _resolve(directory, test["predictions"])
        rows = _artifact(predictions_path)["records"]
        _check_order(rows, test_records, name)
        row = rows[index]
        _require(row["split"] == "test" and row["trajectory_id"] == raw["trajectory_id"]
                 and all(row[key] == raw["observed"][key] for key in ("height", "width")),
                 f"{name} test prediction identity or geometry differs for {raw['sample_id']}")
        _target(row, raw, "target_xy_px")
        xy = row["prediction_xy_px"]
        _require(isinstance(xy, list) and len(xy) == 2
                 and all(type(value) in (int, float) and np.isfinite(value) for value in xy),
                 f"{name} saved test prediction is not a finite XY pair")
        saved[name] = [xy]
        evidence[name] = {
            **{key: binding[key] for key in ("fit_report_sha256", "checkpoint_sha256", "variant",
                                            "width", "depth", "parameter_count", "optimizer_steps")},
            "test_report_sha256": _digest(path), "predictions_sha256": _digest(predictions_path),
        }
    return saved, evidence, selection["cache_manifest_sha256"]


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


def _rolling_predictions(encoder, models, frames, width, height, device, batch_size, row_index, cutoffs,
                         cached_observed):
    import torch
    from .synthetic_single_fit import _AUXILIARY

    rows = []
    cached_predictions, embedding_difference = None, None
    scale = torch.tensor([width - 1, height - 1], dtype=torch.float32, device=device)

    def predict(embeddings, cutoff):
        # Reproduce the evaluation kernel geometry without bringing other test
        # examples into the forecast. These architectures have no batch coupling.
        observed = torch.from_numpy(embeddings).to(device)[None].repeat(batch_size, 1, 1)
        predictions = {}
        for name, model in models.items():
            output = model(observed)
            xy = output[0] if name == _AUXILIARY else output
            _require(xy.shape == (batch_size, 2) and torch.isfinite(xy).all(),
                     f"{name} returned invalid XY at cutoff {cutoff}")
            predictions[name] = (xy[row_index] * scale).tolist()
        return predictions

    with torch.inference_mode():
        for cutoff in cutoffs:
            ranges, clips = _rolling_inputs(frames, cutoff)
            observed = _embeddings(encoder, clips, width=1024)
            if cutoff == CUTOFF_FRAME and cached_observed is not None:
                embedding_difference = float(np.max(np.abs(observed - cached_observed)))
                _require(np.allclose(observed, cached_observed, rtol=_EMBEDDING_RTOL, atol=_EMBEDDING_ATOL),
                         f"fresh initial-cutoff embeddings differ from the pinned NPZ: max delta {embedding_difference}")
                cached_predictions = predict(cached_observed, cutoff)
            rows.append({
                "cutoff_frame": cutoff, "target_frame": cutoff + TARGET_OFFSET,
                "observed_clip_ranges": ranges, "predicted_xy": predict(observed, cutoff),
            })
    return rows, cached_predictions, embedding_difference


def forecast(source_manifest, run_root, device, *, sample_id=None, stride=1, selection_path=None,
             selection_sha256=None, fit_root=None, test_root=None, cache_manifest=None,
             load_encoder=_load_encoder):
    import torch

    source_path = Path(source_manifest).resolve(strict=True)
    _require(type(stride) is int and stride > 0, "stride must be a positive integer")
    payload = source_path.read_bytes()
    source = json.loads(payload)
    _require(source.get("schema_version") == 1, "expected paired source manifest schema version 1")
    source_hash = hashlib.sha256(payload).hexdigest()
    config, test_records, index, sample, sample_selection = _select(source, sample_id)
    record = test_records[index]
    _require(record["sample_id"] == sample.sample_id and record["trajectory_id"] == _trajectory_id(sample),
             "selected source trajectory differs from the deterministic generator")
    frames = np.ascontiguousarray(_paired_frames(source_path.parent, record))
    frames_count = OBSERVED_FRAMES + FUTURE_FRAMES
    _require(frames.shape == (frames_count, config.height, config.width, 3),
             "decoded source is missing frames or has different geometry")
    if device == "cuda:0":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    frozen = None
    cache_reference = None
    archive_hash = None
    options = (selection_path, selection_sha256, fit_root, test_root, cache_manifest)
    if run_root is not None:
        _require(not any(value is not None for value in options), "run root cannot be combined with frozen selection")
        run_root = Path(run_root).resolve(strict=True)
        fit_root = run_root
        bindings, binding_hash, checksum_hash = _legacy_binding(run_root)
    else:
        _require(all(value is not None for value in options),
                 "frozen selection requires its SHA, fit root, test root and cache manifest")
        fit_root, test_root, cache_path = (
            Path(path).resolve(strict=True) for path in (fit_root, test_root, cache_manifest)
        )
        frozen = _frozen_binding(Path(selection_path), selection_sha256, test_root, source_hash)
        bindings, binding_hash, checksum_hash = frozen["winners"], selection_sha256, None
        _, initial_clips = _rolling_inputs(frames, CUTOFF_FRAME)
        cache_reference, archive_hash = _cached_observed(cache_path, frozen, record, initial_clips)
    models, fits, configured_batch = _selected_models(fit_root, bindings, source_hash, device, frozen)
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
        predictions, cached_predictions, embedding_difference = _rolling_predictions(
            encoder, models, frames, config.width, config.height, device, batch_size, row_index,
            CUTOFFS[::stride], cache_reference,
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
    if frozen is None:
        saved, evidence, cache_hash = _predictions(run_root, source_hash, test_records, [index])
    else:
        saved, evidence, cache_hash = _frozen_reference(test_root, frozen, fits, test_records, index)
        cached_differences = {
            name: float(np.max(np.abs(np.asarray(cached_predictions[name]) - saved[name][0])))
            for name in models
        }
        _require(max(cached_differences.values()) == 0.0,
                 f"pinned initial-cutoff NPZ does not exactly reproduce saved predictions: {cached_differences}")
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
        "stride": stride,
        "source_manifest_sha256": source_hash,
        "source_config": source["config"],
        "source_record": record,
        "model_ids": list(models),
        "selection": sample_selection,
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
            **({
                "selection_scope": frozen.get("selection_scope"),
                "selection_plan_sha256": frozen["plan_sha256"],
                "fit_commit": frozen["expected_commit"],
                "initial_cutoff_npz_sha256": archive_hash,
                "initial_cutoff_max_embedding_delta": embedding_difference,
                "initial_cutoff_embedding_rtol": _EMBEDDING_RTOL,
                "initial_cutoff_embedding_atol": _EMBEDDING_ATOL,
                "initial_cutoff_cached_prediction_max_coordinate_delta_px": cached_differences,
            } if frozen is not None else {}),
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-root", type=Path)
    mode.add_argument("--selection", type=Path)
    parser.add_argument("--selection-sha256")
    parser.add_argument("--fit-root", type=Path)
    parser.add_argument("--test-root", type=Path)
    parser.add_argument("--cache-manifest", type=Path)
    parser.add_argument("--sample-id", help="exact test sample ID; defaults to the maximum cutoff speed")
    parser.add_argument("--stride", type=int, default=1, help="forecast every N frames starting at cutoff 72")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    input_roots = [args.source_manifest.resolve().parent]
    input_roots.extend(path.resolve() for path in (args.run_root, args.fit_root, args.test_root) if path)
    input_roots.extend(path.resolve().parent for path in (args.cache_manifest, args.selection) if path)
    if any(output.is_relative_to(root) for root in input_roots):
        parser.error("output must be outside the source and training artifacts")
    if output.exists():
        parser.error("output already exists")
    try:
        report = forecast(
            args.source_manifest, args.run_root, args.device, sample_id=args.sample_id, stride=args.stride,
            selection_path=args.selection, selection_sha256=args.selection_sha256, fit_root=args.fit_root,
            test_root=args.test_root, cache_manifest=args.cache_manifest,
        )
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Saved {len(report['predictions'])} cutoffs for {report['sample_id']} to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
