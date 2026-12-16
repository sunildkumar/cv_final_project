import json
from pathlib import Path
import runpy

import numpy as np

from cv_final_project import bottle_grasp_audit as grasp


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit-bottle-grasp-sensitivity.py"
SENSITIVITY = runpy.run_path(str(SCRIPT))


def make_signals(commands, *, distance=.14, opening=None, height=None, bilateral=None):
    n = len(commands) + 1
    return {
        "command": np.r_[0., commands],
        "distance": np.broadcast_to(distance, n),
        "opening": np.full(n, .04) if opening is None else np.array(opening),
        "height": np.zeros(n) if height is None else np.array(height),
        "left": np.zeros(n, dtype=bool) if bilateral is None else np.array(bilateral, dtype=bool),
        "right": np.zeros(n, dtype=bool) if bilateral is None else np.array(bilateral, dtype=bool),
    }


def episode(signals, *, split="train", original_lift=False):
    row = {
        "episode_id": f"example-{split}", "group_id": f"scene-{split}", "split": split,
        "video_path": f"{split}/full.mp4", "frames_total": len(signals["command"]),
        "grasp_frame": 1 if original_lift else None,
    }
    receipt = {
        "label_status": "stable_upright" if original_lift else "missed_lifted_grasp",
        "noise_std": .2, "native_end_frame": row["frames_total"] - 1,
        "native_stop_reason": "collection_step_cap",
    }
    return row, receipt


def test_fixed_settings_and_baseline_no_attempt_proximity():
    configs = SENSITIVITY["configs"]()
    assert [(cfg.near_m, cfg.withdraw_m) for cfg in configs.values()] == [
        (.10, .15), (.12, .17), (.15, .20), (.20, .25),
    ]
    # The closest frame precedes the close, so the two proximity counts differ.
    signals = make_signals([1, -1, -1, -1], distance=[.09, .14, .14, .14, .14],
                           opening=[.04, .01, .04, .04, .04])
    record = SENSITIVITY["episode_result"](*episode(signals), signals, configs)
    assert record["first_detected_at_near_cm"] == 15
    assert record["changed_from_10cm_at_near_cm"] == [15, 20]
    assert record["proximity"]["closest_frame"] == 0
    assert record["proximity"]["closest_during_close_frame"] == 1
    baseline = SENSITIVITY["summarize"]([record], 10)
    assert baseline["episodes_with_any_attempt"] == 0
    assert baseline["no_detected_attempt"] == {
        "episodes": 1,
        "has_close_command": 1,
        "aperture_motion_gt_2cm": 1,
        "has_close_command_and_aperture_motion_gt_2cm": 1,
        "within_cm_any_frame": {"10": 1, "12": 1, "15": 1, "20": 1},
        "within_cm_during_close": {"10": 0, "12": 0, "15": 1, "20": 1},
    }
    widened = SENSITIVITY["summarize"]([record], 15)
    assert widened["confirmed_misses"] == 1
    assert widened["episodes_with_attempt_added_vs_10cm"] == 1
    assert widened["episodes_with_attempt_removed_vs_10cm"] == 0


def test_three_misses_and_later_lift_count_attempts_and_episodes():
    commands = [1, -1, -1, -1] * 3 + [1, 1, 1, 1]
    height = np.zeros(len(commands) + 1)
    height[14:17] = .031
    contact = np.zeros(len(commands) + 1, dtype=bool)
    contact[13:17] = True
    signals = make_signals(commands, height=height, bilateral=contact)
    record = SENSITIVITY["episode_result"](*episode(signals), signals, SENSITIVITY["configs"]())
    baseline = SENSITIVITY["summarize"]([record], 10)
    assert baseline["episodes_with_lift"] == 1
    assert baseline["confirmed_misses"] == 0
    sensitivity = SENSITIVITY["summarize"]([record], 15)
    assert sensitivity["episodes_with_three_misses"] == 1
    assert sensitivity["episodes_with_three_misses_and_later_lift"] == 1
    assert sensitivity["confirmed_misses_with_later_lift"] == 3
    assert sensitivity["confirmed_misses_without_observed_later_lift"] == 0
    assert record["by_near_cm"]["15"]["three_misses_with_later_lift_frames"] == [12]


def test_report_breaks_down_frozen_development_cohorts(tmp_path, monkeypatch):
    signals = make_signals([1, -1, -1, -1])
    train, train_receipt = episode(signals)
    validation, val_receipt = episode(signals, split="validation", original_lift=True)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"role": "development", "smoke": False, "episodes": [train, validation]}))
    # Keep the real membership loader and substitute fixture telemetry after membership is resolved.
    monkeypatch.setattr(grasp, "DEVELOPMENT_SHA256", grasp.digest(plan))
    receipts = {r["episode_id"]: receipt for r, receipt in [(train, train_receipt), (validation, val_receipt)]}
    runner = SENSITIVITY["run_audit"]
    monkeypatch.setitem(runner.__globals__, "_episode", lambda root, row: (None, receipts[row["episode_id"]], signals))
    output = tmp_path / "audit.json"
    result = runner(plan, tmp_path, output)
    assert result == json.loads(output.read_text())
    assert result["development_plan_sha256"] == grasp.digest(plan)
    summaries = result["summaries"]
    assert summaries["overall"]["all"]["15"]["episodes_with_any_attempt"] == 2
    assert summaries["overall"]["original_missed_lift"]["15"]["episodes"] == 1
    assert summaries["train"]["original_missed_lift"]["15"]["episodes"] == 1
    assert summaries["validation"]["original_missed_lift"]["15"]["episodes"] == 0
    assert summaries["validation"]["original_lift"]["15"]["episodes"] == 1
