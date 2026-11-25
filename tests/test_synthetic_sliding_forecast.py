import json

import numpy as np
import pytest

from cv_final_project.synthetic_sliding_forecast import (
    CUTOFFS, MODEL_ID, MODEL_REVISION, _digest, _paired_frames, _rolling_inputs, forecast,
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


def test_forecast_binds_checkpoints_and_verifies_one_shot_prediction(tmp_path):
    torch = pytest.importorskip("torch")
    from cv_final_project.synthetic_single_fit import _ARCHITECTURES, _AUXILIARY, _model_settings, _new_model

    config = paired_motion_config({"splits": [
        {"name": "test", "size": 2, "speed_min": 1.0, "speed_max": 2.0}
    ]})
    source_path = tmp_path / "source/manifest.json"
    manifest = export_paired_videos(config, source_path.parent)
    run_root = tmp_path / "runs"
    bindings, checksums, recorded_predictions = [], "", {}

    for name in _ARCHITECTURES:
        model_dir = run_root / name
        fit_path = model_dir / "fit/report.json"
        checkpoint = fit_path.parent / "best.ckpt"
        settings = _model_settings(name, 1024, 1)
        model = _new_model(name, settings).eval()
        checkpoint.parent.mkdir(parents=True)
        torch.save({"state_dict": {f"model.{key}": value for key, value in model.state_dict().items()}}, checkpoint)
        common = {
            "schema_version": 1, "status": "passed", "config": {"model": name, "batch_size": 4},
            "source_manifest_sha256": _digest(source_path), "cache_manifest_sha256": "a" * 64,
            "selected_checkpoint": "best.ckpt", "selected_checkpoint_sha256": _digest(checkpoint),
        }
        _write(fit_path, {
            **common, "stage": "fit", "cache_model_id": MODEL_ID, "cache_model_revision": MODEL_REVISION,
            "model_settings": settings, "selection": {"monitor": "validation/mean_xy_error_px", "mode": "min"},
        })
        _write(model_dir / "test/report.json", {
            **common, "stage": "test", "fit_report_sha256": _digest(fit_path),
            "test_metrics": {"sample_count": 2}, "predictions": "predictions.json",
        })
        with torch.inference_mode():
            value = model(torch.zeros((2, 2, 1024)))
            xy = ((value[0] if name == _AUXILIARY else value)[0] * 79).tolist()
        recorded_predictions[name] = xy
        _write(model_dir / "test/predictions.json", {"schema_version": 1, "records": [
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
        bindings.append(binding)
        for key in ("fit_report", "checkpoint"):
            checksums += f"{binding[f'{key}_sha256']}  {binding[key]}\n"

    _write(run_root / "validation-selections.json", bindings)
    (run_root / "validation-selections.sha256").write_text(checksums)
    supplied = []

    class Encoder:
        def encode(self, clips):
            supplied.append(clips.copy())
            return np.zeros((len(clips), 1024), np.float32)

    result = forecast(source_path, run_root, "cpu", load_encoder=lambda device: Encoder())
    assert result["selection"]["candidate_count"] == 2
    assert len(result["predictions"]) == 38
    assert result["predictions"][0]["target_xy"] == result["source_record"]["target_xy"]
    assert result["predictions"][-1]["target_frame"] == 136
    assert result["source_record"] == next(
        row for row in manifest["records"] if row["sample_id"] == result["sample_id"]
    )
    assert result["provenance"]["initial_cutoff_overall_max_coordinate_delta_px"] == 0
    assert result["provenance"]["predictor_device"] == "cpu"
    assert result["provenance"]["predictor_configured_batch_size"] == 4
    assert result["provenance"]["predictor_effective_batch_size"] == 2
    assert result["provenance"]["predictor_row_index_in_batch"] == int(result["sample_id"].split("/")[1])
    frames = _paired_frames(source_path.parent, result["source_record"])
    for index, cutoff in enumerate(CUTOFFS):
        assert result["predictions"][index]["predicted_xy"] == recorded_predictions
        np.testing.assert_array_equal(supplied[index], _rolling_inputs(frames, cutoff)[1])

    checkpoint.write_bytes(checkpoint.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="checkpoint hash differs"):
        forecast(source_path, run_root, "cpu", load_encoder=lambda device: pytest.fail("invalid selection"))
