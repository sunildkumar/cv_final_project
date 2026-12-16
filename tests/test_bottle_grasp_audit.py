import json

import av
import numpy as np
import pytest

from cv_final_project import bottle_grasp_audit as audit
from cv_final_project.video.server import write_rgb_video


def telemetry(commands, *, distance=None, opening=None, height=None, left=None, right=None):
    n = len(commands) + 1
    bottle = np.zeros((n, 3))
    bottle[:, 2] = np.zeros(n) if height is None else height
    gripper = bottle.copy()
    gripper[:, 0] = 0.05 if distance is None else distance
    actions = np.zeros((n - 1, 7))
    actions[:, 6] = commands
    return {
        "object_pos": bottle,
        "gripper_pos": gripper,
        "gripper_opening": np.full(n, 0.04) if opening is None else np.array(opening),
        "left_contact": np.zeros(n, dtype=bool) if left is None else np.array(left, dtype=bool),
        "right_contact": np.zeros(n, dtype=bool) if right is None else np.array(right, dtype=bool),
    }, actions


def test_holding_close_counts_once_and_open_confirms_miss():
    data = telemetry([1, 1, 1, 1, -1, -1, -1], opening=[.04, .02, .01, .01, .01, .03, .04, .04])
    signals = audit.frame_signals(*data)
    assert signals["command"].tolist() == [0, 1, 1, 1, 1, -1, -1, -1]
    attempt, = audit.detect_attempts(signals)
    assert (attempt.start_frame, attempt.reset_frame, attempt.reset_confirmed_frame) == (1, 5, 7)
    assert attempt.outcome == "miss"
    assert attempt.consecutive_misses_after == 1


def test_three_miss_alarm_can_recover_and_counter_restarts():
    commands = [1, -1, -1, -1] * 3 + [1, 1, 1, 1, -1, -1, -1] + [1, -1, -1, -1]
    height = np.zeros(len(commands) + 1)
    height[14:17] = .031
    contact = np.zeros(len(commands) + 1, dtype=bool)
    contact[13:17] = True
    attempts = audit.detect_attempts(audit.frame_signals(*telemetry(
        commands, height=height, left=contact, right=contact,
    )))
    assert [a.outcome for a in attempts] == ["miss", "miss", "miss", "lift", "miss"]
    assert [a.consecutive_misses_after for a in attempts] == [1, 2, 3, 0, 1]
    assert attempts[3].lift_frame == 14
    assert attempts[3].lift_confirmed_frame == 16
    summary = audit.comparison(attempts, native_end_frame=15, native_stop_reason="collection_step_cap")
    assert summary["three_misses_confirmed_frames"] == [12]
    assert summary["three_misses_with_later_lift_frames"] == [12]
    assert summary["first_observed_unrecovered_miss_frame"] == 23
    assert summary["lift_after_native_time_limit_frame"] == 16
    assert len(summary["miss_recoveries"]) == 3


def test_far_close_is_not_an_attempt_and_partial_lift_is_unresolved():
    signals = audit.frame_signals(*telemetry([1, 1, 1], distance=np.full(4, .25)))
    assert audit.detect_attempts(signals) == []
    signals = audit.frame_signals(*telemetry(
        [1, 1, 1, 1], height=[0, 0, .031, .031, .031],
        left=[0, 0, 1, 1, 1], right=[0, 0, 1, 0, 1],
    ))
    attempt, = audit.detect_attempts(signals)
    assert attempt.bilateral_contact
    assert attempt.lift_frame is None
    assert attempt.outcome == "unresolved"


def test_withdrawal_confirms_miss_and_fresh_close_near_can_start_again():
    signals = audit.frame_signals(*telemetry(
        [1, 1, 1, 1, -1, 1], distance=[.05, .05, .17, .18, .17, .05, .05],
        opening=[.04, .02, .01, .01, .01, .04, .02],
    ))
    first, second = audit.detect_attempts(signals)
    assert first.reset_confirmed_frame == 4
    assert first.reset_reason == "withdrawal"
    assert first.outcome == "miss"
    assert second.start_frame == 6


def test_bad_frame_alignment_and_unpinned_plan_are_rejected(tmp_path):
    a, commands = telemetry([1])
    with pytest.raises(ValueError, match="alignment"):
        audit.frame_signals(a, commands[:0])
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"role": "test"}))
    with pytest.raises(ValueError, match="original"):
        audit._load_development(path)


def test_review_selection_prefers_unique_scenes_and_mixes_categories():
    rows = [{
        "episode_id": f"e{i}", "group_id": f"g{i // 2}",
        "split": "train" if i < 4 else "validation", "attempts": [],
        "grasp_frame": None, "miss_recoveries": [],
        "no_detected_attempt": i % 2 == 0,
        "three_misses_confirmed_frames": [], "three_misses_with_later_lift_frames": [],
        "first_observed_unrecovered_miss_frame": None if i % 2 == 0 else 10,
    } for i in range(8)]
    selected = audit.select_review(rows, 4)
    assert len({row["group_id"] for row, _ in selected}) == 4
    assert {category for _, category in selected} == {"no_detected_attempt", "unrecovered_miss"}
    assert selected == audit.select_review(list(reversed(rows)), 4)


def test_video_renderer_preserves_frame_count_and_cadence(tmp_path):
    video, output = tmp_path / "source.mp4", tmp_path / "review.mp4"
    write_rgb_video(video, np.zeros((3, 32, 32, 3), dtype=np.uint8), audit.FPS)
    signals = audit.frame_signals(*telemetry([1, -1]))
    row = {
        "episode_id": "example", "split": "train", "frames_total": 3,
        "native_end_frame": 1, "label_status": "missed_lifted_grasp",
        "attempts": [audit.asdict(a) for a in audit.detect_attempts(signals)],
    }
    audit.render_review(video, output, row, signals, audit.DetectorConfig())
    with av.open(str(output)) as container:
        stream = container.streams.video[0]
        frames = list(container.decode(stream))
        assert stream.average_rate == audit.FPS
        assert len(frames) == 3
        assert [float(frame.pts * frame.time_base) for frame in frames] == [0., .05, .1]
        assert frames[0].width == 384


def test_audit_reads_only_development_rows_and_writes_review(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    directory = raw / "scene-0000" / "attempt-0"
    directory.mkdir(parents=True)
    video = directory / "full.mp4"
    write_rgb_video(video, np.zeros((5, 32, 32, 3), dtype=np.uint8), audit.FPS)
    a, actions = telemetry([1, -1, -1, -1])
    trajectory = directory / "full-trajectory.npz"
    observables = directory / "observables.npz"
    np.savez(trajectory, actions=actions, timestamps=np.arange(5) / audit.FPS)
    np.savez(observables, **a)
    row = {
        "episode_id": "goal2-scene-0000-attempt-0", "group_id": "goal2-scene-0000",
        "split": "train", "video_path": "scene-0000/attempt-0/full.mp4", "frames_total": 5,
        "grasp_frame": None, "release_frame": None, "video_sha256": audit.digest(video),
    }
    receipt = {
        **row, "fps": audit.FPS, "native_end_frame": 4, "native_stop_reason": "collection_step_cap",
        "label_status": "missed_lifted_grasp", "noise_std": 0.0,
        "trajectory_sha256": audit.digest(trajectory), "observables_sha256": audit.digest(observables),
    }
    (directory / "receipt.json").write_text(json.dumps(receipt))
    # The full collection manifest is irrelevant and should never supply audit membership.
    (raw / "manifest.jsonl").write_text("unreadable manifest")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"role": "development", "smoke": False, "episodes": [row]}))
    monkeypatch.setattr(audit, "DEVELOPMENT_SHA256", audit.digest(plan))
    output = tmp_path / "audit"
    result = audit.run_audit(plan, raw, output, review_count=1)
    assert result["total"]["attempt_outcomes"] == {"miss": 1}
    assert result["episodes"][0]["native_time_limit_frame"] == 4
    assert json.loads((output / "audit.json").read_text()) == result
    assert (output / "review.csv").is_file()
    assert (output / result["review"][0]["video"]).is_file()
