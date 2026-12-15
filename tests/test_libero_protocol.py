"""Initial-state grouping, label masks and frozen source binding on CPU."""

from copy import deepcopy
from pathlib import Path

import pytest

from cv_final_project.libero_protocol import audit_protocol, audit_video_hashes, freeze, read_json, stage, window_targets
from cv_final_project.video.data import WindowConfig


def test_frozen_production_membership_and_nested_budgets():
    protocol = read_json(Path(__file__).resolve().parents[1] / "configs/libero-grouped-v1.json")
    assert audit_protocol(protocol) == protocol["audit"]
    counts = protocol["audit"]["splits"]
    assert [counts[k]["episodes"] for k in ("train", "validation", "test", "excluded")] == [647, 137, 139, 150]
    assert sum(counts[k]["groups"] for k in ("train", "validation", "test")) == 450
    assert protocol["single_video_episode_id"] == "libero_10/task-00/attempt-0006"
    assert not protocol["fixture"]


def test_freeze_is_deterministic_and_never_splits_repeated_initial_states(release_protocol, tmp_path):
    root, protocol, config = release_protocol
    a = freeze(root, tmp_path / "a.json", config=config, candidates=16, fixture=True)
    b = freeze(root, tmp_path / "b.json", config=config, candidates=16, fixture=True)
    assert a == b
    assert all(len(g["episode_ids"]) == 2 for g in a["groups"].values())
    assert all(g["split"] == "excluded" for g in a["groups"].values() if g["task_id"] == 4)
    assert {g["split"] for g in a["groups"].values() if g["task_id"] == 0} == {"train", "validation", "test"}


def test_labels_are_prospective_and_censor_post_success_and_tail():
    config = WindowConfig(frames_per_clip=2, context_clips=2, context_stride=1, window_stride=1,
                          future_offsets_seconds=(0.5,))
    row = {"episode_id": "episode", "frames": 11, "fps": 2, "first_success_frame": 8, "ever_success": True}
    labels = {r["start"]: r["target"] for r in window_targets(row, config, horizon=1)}
    assert labels[3] == [0, 1]  # cutoff 2.5s, success 4s outside horizon
    assert labels[4] == [1, 1]  # success at inclusive right endpoint
    assert labels[6] == [0, 0]  # cutoff is already successful
    row.update(first_success_frame=None, ever_success=False)
    labels = {r["start"]: r["target"] for r in window_targets(row, config, horizon=1)}
    assert labels[6] == [0, 1]
    assert labels[7] == [0, 0]  # 4.5s cutoff; insufficient follow-up


def test_budget_leakage_and_duplicate_membership_are_rejected(release_protocol):
    _, path, _ = release_protocol
    protocol = read_json(path)
    bad = deepcopy(protocol)
    nontraining = next(k for k, g in bad["groups"].items() if g["split"] == "test")
    bad["label_budgets"]["10"].append(nontraining)
    with pytest.raises(ValueError, match="training groups"):
        audit_protocol(bad)
    bad = deepcopy(protocol)
    groups = list(bad["groups"].values())
    groups[1]["episode_ids"].append(groups[0]["episode_ids"][0])
    with pytest.raises(ValueError, match="multiple groups"):
        audit_protocol(bad)


def test_metadata_tampering_and_stage_overwrite_are_rejected(release_protocol, tmp_path):
    root, protocol, _ = release_protocol
    stage(root, protocol, tmp_path / "stage", gate=True)
    with pytest.raises(FileExistsError):
        stage(root, protocol, tmp_path / "stage", gate=True)
    (root / "videos/metadata.jsonl").write_text("corrupt")
    with pytest.raises(ValueError, match="differs"):
        stage(root, protocol, tmp_path / "other")


def test_duplicate_source_video_bytes_cannot_cross_splits():
    rows = [{"episode_id": "a", "video_sha256": "same"}, {"episode_id": "b", "video_sha256": "same"}]
    with pytest.raises(ValueError, match="video bytes"):
        audit_video_hashes(rows, {"a": ("train", "group-a"), "b": ("test", "group-b")})
