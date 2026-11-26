import json

import numpy as np
import pytest

from cv_final_project.synthetic_sliding_forecast import (
    CUTOFFS, MODEL_ID, MODEL_REVISION, _decoded_sha256, _digest, _paired_frames, _rolling_inputs, forecast,
)
from cv_final_project.synthetic_video import export_paired_videos, paired_motion_config


def test_rolling_inputs_use_only_frames_at_or_before_cutoff():
    assert CUTOFFS == tuple(range(72, 110))
    frames = np.broadcast_to(np.arange(137, dtype=np.uint8)[:, None, None, None], (137, 2, 2, 3))
    for cutoff in CUTOFFS:
        ranges, inputs = _rolling_inputs(frames, cutoff)
        assert ranges == [[cutoff - 72, cutoff - 9], [cutoff - 63, cutoff]]
        assert inputs.shape == (2, 3, 64, 2, 2)
        np.testing.assert_array_equal(inputs[0, 0, :, 0, 0], np.arange(cutoff - 72, cutoff - 8))
        np.testing.assert_array_equal(inputs[1, 0, :, 0, 0], np.arange(cutoff - 63, cutoff + 1))


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.mark.parametrize("frozen", [False, True])
def test_forecast_binds_checkpoints_and_verifies_one_shot_prediction(tmp_path, frozen):
    torch = pytest.importorskip("torch")
    from cv_final_project.synthetic_single_fit import _ARCHITECTURES, _AUXILIARY, _model_settings, _new_model

    config = paired_motion_config({"splits": [
        {"name": "test", "size": 2, "speed_min": 1.0, "speed_max": 2.0}
    ]})
    source_path = tmp_path / "source/manifest.json"
    manifest = export_paired_videos(config, source_path.parent)
    run_root = tmp_path / "runs"
    test_root = tmp_path / "tests" if frozen else run_root
    cache_hash = "a" * 64
    if frozen:
        sample_id = "test/000001"
        record = manifest["records"][1]
        frames = _paired_frames(source_path.parent, record)
        ranges, clips = _rolling_inputs(frames, CUTOFFS[0])
        cache_path = tmp_path / "cache/manifest.json"
        cache_path.parent.mkdir()
        archive = cache_path.parent / "selected.npz"
        np.savez(archive, observed_embeddings=np.zeros((2, 1024), np.float32), sample_id=sample_id,
                 cutoff_frame=CUTOFFS[0], observed_clip_ranges=ranges)
        _write(cache_path, {
            "schema_version": 1, "source_manifest_sha256": _digest(source_path),
            "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
            "frames_per_clip": 64, "embedding_width": 1024, "embedding_dtype": "float32",
            "include_future": True, "records": [{
                **record, "file": archive.name, "archive_sha256": _digest(archive),
                **{f"{key}_sha256": record[key]["sha256"] for key in ("observed", "future")},
                "observed_window_sha256": _decoded_sha256(clips),
                "latest_clip_sha256": _decoded_sha256(clips[-1]),
            }],
        })
        cache_hash = _digest(cache_path)
    bindings, checksums, recorded_predictions = [], "", {}

    for name in _ARCHITECTURES:
        model_dir = run_root / name
        if frozen:
            model_dir /= "long2x"
        fit_path = model_dir / "fit/report.json"
        test_dir = test_root / name / "test"
        checkpoint = fit_path.parent / "best.ckpt"
        settings = _model_settings(name, 1024, 1)
        model = _new_model(name, settings).eval()
        checkpoint.parent.mkdir(parents=True)
        torch.save({"state_dict": {f"model.{key}": value for key, value in model.state_dict().items()}}, checkpoint)
        common = {
            "schema_version": 1, "status": "passed", "config": {"model": name, "batch_size": 4},
            "source_manifest_sha256": _digest(source_path), "cache_manifest_sha256": cache_hash,
            "selected_checkpoint": "best.ckpt", "selected_checkpoint_sha256": _digest(checkpoint),
            "cache_model_id": MODEL_ID, "cache_model_revision": MODEL_REVISION, "model_settings": settings,
            "selection": {"monitor": "validation/mean_xy_error_px", "mode": "min"},
        }
        capacity = {"width": 128, "depth": 2 if name == "causal_transformer" else 1}
        count = sum(parameter.numel() for parameter in model.parameters())
        if frozen:
            common["config"].update(capacity)
            common.update(parameter_count=count, optimizer_steps=9600)
        _write(fit_path, {
            **common, "stage": "fit",
        })
        _write(test_dir / "report.json", {
            **common, "stage": "test", "fit_report_sha256": _digest(fit_path),
            "test_metrics": {"sample_count": 2}, "predictions": "predictions.json",
        })
        with torch.inference_mode():
            value = model(torch.zeros((2, 2, 1024)))
            xy = ((value[0] if name == _AUXILIARY else value)[0] * 79).tolist()
        recorded_predictions[name] = xy
        _write(test_dir / "predictions.json", {"schema_version": 1, "records": [
            {
                **row, "width": 80, "height": 80,
                "target_xy_px": row["target_xy"], "prediction_xy_px": xy,
            } for row in manifest["records"]
        ]})
        binding = {
            "model": name,
            "fit_report": str(fit_path.relative_to(run_root)), "fit_report_sha256": _digest(fit_path),
            "checkpoint": str(checkpoint.relative_to(run_root)), "checkpoint_sha256": _digest(checkpoint),
        }
        if frozen:
            binding.update(variant="long2x", parameter_count=count, optimizer_steps=9600, **capacity)
        bindings.append(binding)
        for key in ("fit_report", "checkpoint"):
            checksums += f"{binding[f'{key}_sha256']}  {binding[key]}\n"

    options = {}
    if frozen:
        frozen_path = tmp_path / "selection.json"
        _write(frozen_path, {
            "schema_version": 1, "status": "passed", "plan_sha256": "b" * 64, "expected_commit": "c" * 40,
            "source_manifest_sha256": _digest(source_path), "cache_manifest_sha256": cache_hash,
            "selection_scope": "long2x-only", "candidates": bindings, "winners": bindings,
        })
        (test_root / "frozen-selection.json").write_bytes(frozen_path.read_bytes())
        options.update(sample_id=sample_id, stride=7, selection_path=frozen_path,
                       selection_sha256=_digest(frozen_path), fit_root=run_root, test_root=test_root,
                       cache_manifest=cache_path)
    else:
        _write(run_root / "validation-selections.json", bindings)
        (run_root / "validation-selections.sha256").write_text(checksums)
    input_run_root = None if frozen else run_root
    supplied = []

    class Encoder:
        def encode(self, clips):
            supplied.append(clips.copy())
            return np.zeros((len(clips), 1024), np.float32)

    result = forecast(source_path, input_run_root, "cpu", load_encoder=lambda device: Encoder(), **options)
    assert result["selection"]["candidate_count"] == 2
    expected_cutoffs = CUTOFFS[::options.get("stride", 1)]
    assert len(result["predictions"]) == len(expected_cutoffs)
    assert result["predictions"][0]["target_xy"] == result["source_record"]["target_xy"]
    assert result["predictions"][-1]["target_frame"] == expected_cutoffs[-1] + 27
    assert result["source_record"] == next(
        row for row in manifest["records"] if row["sample_id"] == result["sample_id"]
    )
    assert result["provenance"]["initial_cutoff_overall_max_coordinate_delta_px"] == 0
    assert result["provenance"]["predictor_device"] == "cpu"
    assert result["provenance"]["predictor_configured_batch_size"] == 4
    assert result["provenance"]["predictor_effective_batch_size"] == 2
    assert result["provenance"]["predictor_row_index_in_batch"] == int(result["sample_id"].split("/")[1])
    frames = _paired_frames(source_path.parent, result["source_record"])
    for index, cutoff in enumerate(expected_cutoffs):
        assert result["predictions"][index]["predicted_xy"] == recorded_predictions
        np.testing.assert_array_equal(supplied[index], _rolling_inputs(frames, cutoff)[1])

    if frozen:
        assert result["sample_id"] == sample_id
        assert result["stride"] == 7
        assert result["provenance"]["selection_scope"] == "long2x-only"
        assert result["provenance"]["initial_cutoff_npz_sha256"] == _digest(archive)
        assert result["provenance"]["initial_cutoff_max_embedding_delta"] == 0
        assert set(result["provenance"]["initial_cutoff_cached_prediction_max_coordinate_delta_px"].values()) == {0}
        old = archive.read_bytes()
        archive.write_bytes(old + b"changed")
        with pytest.raises(ValueError, match="NPZ hash differs"):
            forecast(source_path, input_run_root, "cpu", load_encoder=lambda device: Encoder(), **options)
        archive.write_bytes(old)
        test_report = test_dir / "report.json"
        old = test_report.read_bytes()
        _write(test_report, {**json.loads(old), "cache_manifest_sha256": "d" * 64})
        with pytest.raises(ValueError, match="test report disagrees"):
            forecast(source_path, input_run_root, "cpu", load_encoder=lambda device: Encoder(), **options)
        test_report.write_bytes(old)
    checkpoint.write_bytes(checkpoint.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="checkpoint hash differs"):
        forecast(source_path, input_run_root, "cpu", load_encoder=lambda device: pytest.fail("invalid selection"),
                 **options)
