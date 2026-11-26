"""Check local regeneration and rolling-video timing without a model runtime."""

import json

import av
import numpy as np
import pytest

from cv_final_project.synthetic import MotionDataset, positions_at
from cv_final_project.synthetic_pilot_playback import _PANELS
from cv_final_project.synthetic_sliding_playback import render_video
from cv_final_project.synthetic_video import _trajectory_id, paired_motion_config


@pytest.fixture
def forecasts(tmp_path):
    config = paired_motion_config()
    sample = MotionDataset(config, "test")[0]
    trajectory_id = _trajectory_id(sample)
    positions = positions_at(np.arange(137) * config.dt, sample.initial_position,
                             sample.initial_velocity, sample.acceleration)
    rows = []
    for cutoff in range(72, 110):
        target = cutoff + 27
        rows.append({
            "cutoff_frame": cutoff, "target_frame": target, "target_xy": positions[target].tolist(),
            "predicted_xy": {name: (positions[target] + [2, 2]).tolist() for name in _PANELS},
            "observed_clip_ranges": [[cutoff - 72, cutoff - 9], [cutoff - 63, cutoff]],
        })
    payload = {
        "schema_version": 1, "sample_id": sample.sample_id, "trajectory_id": trajectory_id,
        "split": "test", "fps": 9, "width": 80, "height": 80, "model_ids": list(_PANELS),
        "predictions": rows, "frames_xy": positions.tolist(), "source_manifest_sha256": "a" * 64,
        "source_config": config.to_dict(),
        "source_record": {
            "sample_id": sample.sample_id, "trajectory_id": trajectory_id, "split": "test",
            "target_xy": positions[99].tolist(),
        },
    }
    path = tmp_path / "forecasts.json"
    path.write_text(json.dumps(payload))
    return path


def test_render_shows_forecast_marker_only_during_issued_cutoffs(forecasts, tmp_path):
    output = render_video(forecasts, tmp_path / "roll.mp4")
    with av.open(str(output)) as container:
        assert container.streams.video[0].average_rate == 9
        frames = list(container.decode(video=0))
    # One second of leading context and four held frames for every source cutoff.
    assert len(frames) == 9 + 4 * 38
    for frame, marker in [(8, False), (9, True), (12, True), (13, True), (160, True)]:
        rgb = frames[frame].to_ndarray(format="rgb24")[160:445, 40:350]
        cyan = (rgb[..., 0] < 110) & (rgb[..., 1] > 150) & (rgb[..., 2] > 140)
        orange = (rgb[..., 0] > 200) & (rgb[..., 1] > 100) & (rgb[..., 2] < 130)
        assert bool(cyan.any()) is marker
        assert bool(orange.any()) is marker


def test_refuses_ground_truth_mismatch_before_render(forecasts, tmp_path):
    payload = json.loads(forecasts.read_text())
    payload["predictions"][0]["target_xy"][0] += 1
    forecasts.write_text(json.dumps(payload))
    output = tmp_path / "bad.mp4"
    with pytest.raises(ValueError, match="ground truth differs"):
        render_video(forecasts, output)
    assert not output.exists()


def test_refuses_missing_cutoff(forecasts, tmp_path):
    payload = json.loads(forecasts.read_text())
    del payload["predictions"][1]
    forecasts.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="every forecast cutoff"):
        render_video(forecasts, tmp_path / "missing.mp4")


@pytest.mark.parametrize("include_last", [False, True])
def test_stride_and_hold_set_video_length(forecasts, tmp_path, include_last):
    payload = json.loads(forecasts.read_text())
    payload["stride"] = 8
    predictions = payload["predictions"]
    payload["predictions"] = predictions[::8]
    if include_last:
        payload["predictions"].append(predictions[-1])
    forecasts.write_text(json.dumps(payload))
    output = render_video(forecasts, tmp_path / "strided.mp4", hold_frames=2)
    with av.open(str(output)) as container:
        assert sum(1 for _ in container.decode(video=0)) == 9 + 2 * (5 + int(include_last))


def test_requires_positive_playback_and_forecast_cadence(forecasts, tmp_path):
    output = tmp_path / "invalid.mp4"
    with pytest.raises(ValueError, match="hold frames must be a positive integer"):
        render_video(forecasts, output, hold_frames=0)
    payload = json.loads(forecasts.read_text())
    payload["stride"] = 0
    forecasts.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="forecast stride must be a positive integer"):
        render_video(forecasts, output)
    assert not output.exists()
