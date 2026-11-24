"""Offline rendering and provenance checks for the fixed qualitative samples."""

import hashlib
import json
from pathlib import Path

import av
import numpy as np
import pytest

from cv_final_project.synthetic_pilot_playback import _PANELS, write_playbacks
from cv_final_project.synthetic_video import _write_video


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


@pytest.fixture
def artifacts(tmp_path):
    dataset = tmp_path / "dataset"
    (dataset / "test/observed").mkdir(parents=True)
    (dataset / "test/future").mkdir()
    rows = []
    for i in range(4):
        observed = np.zeros((73, 32, 40), dtype=np.uint8)
        future = np.zeros((64, 32, 40), dtype=np.uint8)
        observed[:, 8, 8 + i] = 255
        future[:, 12, 12 + i] = 255
        filename = f"{i}.mkv"
        rows.append({
            "sample_id": f"test/{i}", "trajectory_id": f"trajectory-{i}", "split": "test",
            "observed": _write_video(dataset, Path("test/observed") / filename, observed, 0),
            "future": _write_video(dataset, Path("test/future") / filename, future, 73),
            "cutoff_frame": 72, "target_frame": 99, "target_xy": [12 + i, 12],
        })
    source = dataset / "manifest.json"
    _json(source, {"schema_version": 1, "records": rows})
    run = tmp_path / "runs"
    bindings = []
    for i, model in enumerate(_PANELS):
        fit_dir, test_dir = run / model / "fit", run / model / "test"
        fit_dir.mkdir(parents=True)
        checkpoint = fit_dir / "best.ckpt"
        checkpoint.write_text(model)
        context = {
            "schema_version": 1, "status": "passed", "config": {"model": model},
            "cache_manifest_sha256": "c" * 64, "source_manifest_sha256": _sha(source),
            "selected_checkpoint": checkpoint.name, "selected_checkpoint_sha256": _sha(checkpoint),
        }
        fit = fit_dir / "report.json"
        _json(fit, {**context, "stage": "fit"})
        _json(test_dir / "report.json", {
            **context, "stage": "test", "fit_report_sha256": _sha(fit),
            "test_metrics": {"sample_count": len(rows)}, "predictions": "predictions.json",
        })
        _json(test_dir / "predictions.json", {"schema_version": 1, "records": [
            {
                **{key: row[key] for key in (
                    "sample_id", "trajectory_id", "split", "cutoff_frame", "target_frame",
                )},
                "width": 40, "height": 32, "target_xy_px": row["target_xy"],
                "prediction_xy_px": [18 + i, 16 + i],
            }
            for row in rows
        ]})
        bindings.append({
            "model": model, "fit_report": fit.relative_to(run).as_posix(),
            "fit_report_sha256": _sha(fit), "checkpoint": checkpoint.relative_to(run).as_posix(),
            "checkpoint_sha256": _sha(checkpoint),
        })
    _json(run / "validation-selections.json", bindings)
    return run, source, tmp_path / "playbacks"


def test_renders_first_upper_middle_last_at_nine_fps(artifacts):
    run, source, output = artifacts
    report = write_playbacks(run, source, output)
    assert json.loads((output / "manifest.json").read_text()) == report
    assert report["source_manifest_sha256"] == _sha(source)
    assert [entry["sample_id"] for entry in report["videos"]] == ["test/0", "test/2", "test/3"]
    assert report["future_local_target_frame"] == 26
    for entry in report["videos"]:
        path = output / entry["file"]
        assert entry["sha256"] == _sha(path)
        with av.open(str(path)) as container:
            assert container.streams.video[0].average_rate == 9
            frames = list(container.decode(video=0))
        assert len(frames) == 137
        for i in (71, 72, 98, 99, 100):
            rgb = frames[i].to_ndarray(format="rgb24")
            cyan = (rgb[..., 0] < 110) & (rgb[..., 1] > 150) & (rgb[..., 2] > 140)
            assert bool(cyan.any()) is (i == 99)
        assert set(entry["prediction_xy_px"]) == set(_PANELS)


def test_refuses_reordered_predictions(artifacts):
    run, source, output = artifacts
    path = run / "current_clip_mlp/test/predictions.json"
    payload = json.loads(path.read_text())
    payload["records"].reverse()
    _json(path, payload)
    with pytest.raises(ValueError, match="ordered test IDs differ"):
        write_playbacks(run, source, output)
    assert not output.exists()
