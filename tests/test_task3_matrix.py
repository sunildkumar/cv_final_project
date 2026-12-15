import json
from pathlib import Path
import runpy

import pytest

matrix = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/task3_matrix.py"))


def test_production_plan_requires_matched_encoders_and_grouped_scenes(tmp_path):
    for folder, encoder in (("vjepa", "vjepa2"), ("dino", "dinov2")):
        directory = tmp_path / folder
        directory.mkdir()
        rows = []
        for scene in range(200):
            split = "train" if scene < 140 else "validation" if scene < 170 else "test"
            for attempt in range(5):
                rows.append(dict(scene_id=scene, scene_sha256=str(scene), split=split,
                                 episode_id=f"{scene}-{attempt}", video_sha256="v", frames=160,
                                 first_success_frame=None, fps=20, plan_sha256="p", receipt_sha256="r",
                                 encoder=encoder, revision="a", model_id="b", clip_frames=16, stride=16))
        manifest = directory / "manifest.jsonl"
        manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    freeze = matrix["production_plan"]
    assert len(json.loads(freeze(tmp_path))["fits"]) == 9
    reset = tmp_path / "reset"
    reset.mkdir()
    source = (tmp_path / "dino/manifest.jsonl").read_text().splitlines()
    static = [dict(json.loads(line), frame_source="reset", clip_frames=1, stride=0) for line in source]
    (reset / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in static))
    assert len(json.loads(freeze(tmp_path, "monitor", "include"))["fits"]) == 10
    assert json.loads(freeze(tmp_path, "monitor", "only"))["fits"] == [["reset", "mlp", 0]]
    static[0]["frame_source"] = "latest"
    (reset / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in static))
    with pytest.raises(ValueError, match="frame source"):
        freeze(tmp_path, "monitor", "include")
    rows[0]["frames"] = 200
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="different rollouts"):
        freeze(tmp_path)
    rows[0]["split"] = "test"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="split"):
        freeze(tmp_path)


def test_forecast_matrix():
    import argparse

    assert matrix["horizon_frames"]("4.8") == 96
    with pytest.raises(argparse.ArgumentTypeError):
        matrix["horizon_frames"]("0.81")
    assert len(list(matrix["variants"]("include", 64))) == 10
    assert len(list(matrix["variants"]("include", 0))) == 6
