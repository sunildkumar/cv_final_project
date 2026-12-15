import json
from pathlib import Path

import pytest

from cv_final_project.video.bottle_oracle_cache import CAMERA, write_json
from cv_final_project.video.bottle_scale_cache import main, plan_chunk
from cv_final_project.video.folder_cache import _sha256


def seal_scene(path, scene, split):
    group = f"goal2-scene-{scene:04d}"
    rows = [{
        "group_id": group, "episode_id": f"{group}-attempt-{attempt}",
        "scene_id": scene, "attempt": attempt,
        "video_path": f"scene-{scene:04d}/attempt-{attempt}/full.mp4",
        "video_sha256": "a" * 64, "initial_state_sha256": "b" * 64,
        "plan_sha256": "c" * 64, "fps": 20, "camera": CAMERA,
        "first_frame": 0, "last_frame": 99, "frames_total": 100,
        "grasp_frame": 40 if attempt == 0 else None,
        "release_frame": 59 if attempt == 0 else None,
        "upright_supported_at_2s": True if attempt == 0 else None,
    } for attempt in range(5)]
    manifest = path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    write_json(path / "seal.json", {
        "scenes": [scene], "split": split, "attempts": len(rows),
        "manifest_sha256": _sha256(manifest), "plan_sha256": "c" * 64,
    })


def test_plans_include_dense_missed_grasps_and_keep_test_event_only(tmp_path):
    train = tmp_path / "train"
    test = tmp_path / "test"
    train.mkdir()
    test.mkdir()
    seal_scene(train, 200, "train")
    seal_scene(test, 760, "test")
    train_plan = plan_chunk(train, "development")
    assert len(train_plan["episodes"]) == 5
    assert train_plan["episodes"][1]["current_ends"] == [15, 35, 55]
    assert train_plan["episodes"][1]["future_ends"] == [55, 75, 95]
    test_plan = plan_chunk(test, "test")
    assert len(test_plan["episodes"]) == 1
    row = test_plan["episodes"][0]
    assert not row["dense_indices"]
    assert [row["current_ends"][i] for i in row["evaluation_indices"]] == [55, 51, 43, 27, 19]
    with pytest.raises(ValueError, match="producer seal or role differs"):
        plan_chunk(test, "development")
    (test / "manifest.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="producer seal or role differs"):
        plan_chunk(test, "test")


def test_plan_publication_cannot_overwrite_prior_output(tmp_path, monkeypatch):
    seal_scene(tmp_path, 200, "train")
    plan = tmp_path / "plan.json"
    monkeypatch.setattr("sys.argv", ["cache", "plan", str(tmp_path), "--role", "development", "--output", str(plan)])
    main()
    before = plan.read_bytes()
    with pytest.raises(FileExistsError):
        main()
    assert plan.read_bytes() == before
    assert not Path(tmp_path / "plan.tmp.json").exists()
