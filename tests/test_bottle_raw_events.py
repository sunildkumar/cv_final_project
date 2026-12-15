import json

import numpy as np
import pytest
pytest.importorskip("torch")

from cv_final_project import bottle_raw_events as events
from cv_final_project.bottle_grasp_audit import Attempt
from cv_final_project.video import bottle_outcomes
from cv_final_project.video.collection import digest


@pytest.fixture
def audited_episode(tmp_path):
    group = "goal2-scene-0200"
    episode = f"{group}-attempt-0"
    relative = "scene-0200/attempt-0/full.mp4"
    video = tmp_path / relative
    video.parent.mkdir(parents=True)
    video.touch()
    directory = video.parent
    n = 76
    actions = np.zeros((n - 1, 7))
    np.savez(directory / "full-trajectory.npz", actions=actions, timestamps=np.arange(n) / 20)
    zero = np.zeros(n, dtype=bool)
    observables = {
        "object_pos": np.zeros((n, 3)), "object_rot": np.tile(np.eye(3), (n, 1, 1)),
        "gripper_pos": np.ones((n, 3)), "gripper_opening": np.full(n, .03),
        "left_contact": zero, "right_contact": zero, "target_contact": zero, "success": zero,
    }
    np.savez(directory / "observables.npz", **observables)
    native = directory / "native" / "receipt.json"
    native.parent.mkdir()
    native.write_text(json.dumps({
        "episode_id": episode, "fps": 20, "plan_sha256": "a" * 64,
        "steps": 70, "frames": 71, "stop_reason": "environment_time_limit",
    }))
    row = {
        "episode_id": episode, "group_id": group, "split": "train",
        "frames_total": n, "video_path": str(video), "video_sha256": "b" * 64,
    }
    receipt = {
        **row, **bottle_outcomes.label(observables), "scene_id": 200, "attempt": 0,
        "video_path": relative, "fps": 20, "plan_sha256": "a" * 64, "native_end_frame": 70,
        "native_stop_reason": "environment_time_limit", "native_receipt_sha256": digest(native),
        "trajectory_sha256": digest(directory / "full-trajectory.npz"),
        "observables_sha256": digest(directory / "observables.npz"),
    }
    (directory / "receipt.json").write_text(json.dumps(receipt))
    return row, directory


def test_reads_receipt_relative_telemetry_and_retains_no_attempt_timeout(audited_episode):
    row, _ = audited_episode
    result = events._candidate_row(row, *events._read_episode(row))
    candidates = result["candidates"]
    assert result["label_status"] == "missed_lifted_grasp"
    assert result["last_observed_frame"] == 75
    assert candidates["no_detected_attempt"]
    assert candidates["native_time_limit_frame"] == 70
    assert candidates["assessed_placement"] is None
    assert candidates["unrecovered_miss_frames"] == []


def test_rejects_changed_observables(audited_episode):
    row, directory = audited_episode
    (directory / "observables.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="telemetry digest mismatch"):
        events._read_episode(row)


def test_reports_tip_confirmation_recovery_and_unresolved_separately(audited_episode, monkeypatch):
    row, _ = audited_episode
    receipt, signals = events._read_episode(row)
    receipt.update(label_status="tip", release_frame=30, release_confirmation_frame=32,
                   assessment_frame=70, post_release_tip_frame=52, upright_supported_at_2s=False)
    attempts = [
        Attempt(1, "test", .1, .01, reset_confirmed_frame=5, outcome="miss"),
        Attempt(7, "test", .1, .01, lift_confirmed_frame=11, outcome="lift"),
        Attempt(60, "test", .1, .01, reset_confirmed_frame=64, outcome="miss"),
        Attempt(73, "test", .1, .01),
    ]
    monkeypatch.setattr(events, "detect_attempts", lambda signals, config: attempts)
    candidates = events._candidate_row(row, receipt, signals)["candidates"]
    assert candidates["confirmed_tip"] == {"onset_frame": 52, "confirmed_frame": 54}
    assert candidates["assessed_placement"] == {"frame": 70, "outcome": "tip", "stable_upright": False}
    assert candidates["miss_recoveries"] == [{"miss_confirmed_frame": 5, "later_lift_confirmed_frame": 11}]
    assert candidates["unrecovered_miss_frames"] == [64]
    assert candidates["unresolved_attempt_start_frames"] == [73]


def test_refuses_unpinned_plan(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text("{}")
    with pytest.raises(ValueError, match="SHA-256 differs"):
        events.build_inventory(plan, "0" * 64)


def test_only_assessment_angle_accepts_roundoff():
    key = "tilt_at_assessment_deg"
    assert events._matches(key, 42.758184111444464, 42.75818411144447)
    assert not events._matches(key, 42., 42.000001)
    assert not events._matches(key, None, 0.)
    assert not events._matches("release_frame", 42, 42 + 1e-12)
