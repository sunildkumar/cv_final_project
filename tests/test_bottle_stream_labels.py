from dataclasses import asdict
import json

import numpy as np
import pytest

from cv_final_project.bottle_stream_labels import DETECTOR, build_labels


def _episode(scene, *, native, split, total=96, misses=(), lifts=(), placement=None, tip=None):
    group = f"goal2-scene-{scene:04d}"
    last_lift = max(lifts, default=-1)
    unrecovered = [frame for frame in misses if frame >= last_lift]
    assessed = None if placement is None else {
        "frame": placement[0], "outcome": placement[1],
        "stable_upright": placement[1] == "stable_upright",
    }
    return {
        "episode_id": f"{group}-attempt-0", "group_id": group, "scene_id": scene,
        "split": split, "frames_total": total, "native_end_frame": native,
        "last_observed_frame": total - 1, "native_stop_reason": "environment_time_limit",
        "label_status": "missed_lifted_grasp" if assessed is None else assessed["outcome"],
        "release_frame": None,
        "assessment_frame": None if assessed is None else assessed["frame"],
        "attempts": [
            *({"outcome": "miss", "reset_confirmed_frame": frame} for frame in misses),
            *({"outcome": "lift", "lift_confirmed_frame": frame} for frame in lifts),
        ],
        "candidates": {
            "confirmed_miss_frames": list(misses), "unrecovered_miss_frames": unrecovered,
            "first_observed_unrecovered_miss_frame": min(unrecovered, default=None),
            "confirmed_tip": None if tip is None else {"onset_frame": tip - 2, "confirmed_frame": tip},
            "assessed_placement": assessed, "no_detected_attempt": not (misses or lifts),
        },
    }


def _indexes(*episodes):
    plan = "a" * 64
    pooled = {
        "schema_version": 1, "frames_per_clip": 16, "stride_frames": 10,
        "plan_sha256": plan, "episodes": [],
    }
    events = {
        "schema_version": 1, "role": "development", "candidate_only": True,
        "fps": 20, "grasp_detector": asdict(DETECTOR), "raw_plan_sha256": plan,
        "episodes": list(reversed(episodes)),
    }
    start = 0
    for index, episode in enumerate(episodes, 1):
        ends = list(range(15, episode["frames_total"], 10))
        stop = start + len(ends)
        pooled["episodes"].append({
            **{field: episode[field] for field in ("episode_id", "group_id", "split", "frames_total")},
            "ends": ends, "row_start": start, "row_stop": stop, "video_sha256": f"{index:064x}",
        })
        start = stop
    return events, pooled


def test_preterminal_observations_use_exact_future_and_admit_post_native_placement():
    arrays, summary = build_labels(*_indexes(
        _episode(1, native=25, split="train", misses=(17, 27), lifts=(30,),
                 placement=(65, "stable_upright")),
        _episode(2, native=45, split="validation", total=46, misses=(45,)),
    ))
    np.testing.assert_array_equal(arrays["current"], [0, 1, 2, 3, 4, 9, 10, 11])
    np.testing.assert_array_equal(arrays["future"], [4, 5, 6, 7, 8, -1, -1, -1])
    np.testing.assert_array_equal(arrays["end"], [15, 25, 35, 45, 55, 15, 25, 35])
    np.testing.assert_array_equal(arrays["episode"], [0, 0, 0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(arrays["scene"], [1, 1, 1, 1, 1, 2, 2, 2])
    np.testing.assert_array_equal(arrays["train"], [True] * 5 + [False] * 3)
    assert arrays["train"].dtype == bool
    np.testing.assert_array_equal(arrays["target"], [0, 2, 2, 2, 2, 1, 1, 1])
    assert summary["event_counts"]["train"]["misses_with_later_lift"] == 2
    assert summary["event_counts"]["train"]["terminal_events_after_native_end"] == 1
    assert summary["event_counts"]["validation"]["unrecovered_miss"] == 1
    assert summary["matched_class_counts"]["train"] == {"continue": 1, "fail": 0, "complete": 4}
    assert summary["coverage_by_split"]["validation"]["fail"]["missing_future"] == 3
    assert summary["censoring"]["train"]["post_native_observations_included"] == 3
    json.dumps(summary, allow_nan=False)


def test_no_event_timeout_censors_beyond_native_even_with_a_future_embedding():
    arrays, summary = build_labels(*_indexes(_episode(1, native=55, split="train")))
    np.testing.assert_array_equal(arrays["end"], [15, 25, 35, 45, 55])
    np.testing.assert_array_equal(arrays["target"], [0, -1, -1, -1, -1])
    np.testing.assert_array_equal(arrays["future"], [4, 5, 6, 7, 8])
    assert summary["censoring"]["train"] == {
        "episodes_at_native_time_limit": 1, "episodes_with_no_detected_attempt": 1,
        "post_native_observations_excluded": 4, "unknown_horizon_observations": 4,
    }
    assert summary["outcome_coverage_by_split"]["train"]["censored"]["unknown"]["matched"] == 4


def test_earliest_event_and_tie_priority_use_confirmation_frames():
    arrays, summary = build_labels(*_indexes(
        _episode(1, native=95, split="train", misses=(35,), lifts=(20,),
                 tip=35, placement=(75, "tip")),
        _episode(2, native=95, split="train", misses=(33,), lifts=(20,),
                 tip=35, placement=(75, "tip")),
        _episode(3, native=95, split="validation", placement=(45, "off_target_drop")),
    ), horizon_frames=10)
    np.testing.assert_array_equal(arrays["target"], [0, 1, 0, 1, 0, 0, 1])
    assert summary["event_counts"]["train"]["tip"] == 1
    assert summary["event_counts"]["train"]["unrecovered_miss"] == 1
    assert summary["event_counts"]["validation"]["off_target_drop"] == 1


def test_tip_does_not_stop_observations_at_onset():
    arrays, _ = build_labels(*_indexes(
        _episode(1, native=95, split="train", tip=36, placement=(75, "tip")),
    ), horizon_frames=10)
    np.testing.assert_array_equal(arrays["end"], [15, 25, 35])
    np.testing.assert_array_equal(arrays["target"], [0, 0, 1])


@pytest.mark.parametrize(("change", "message"), [
    (lambda events, pooled: pooled.update(plan_sha256="b" * 64), "different raw plans"),
    (lambda events, pooled: pooled["episodes"][0].update(row_start=1), "row span"),
    (lambda events, pooled: pooled["episodes"][0].update(split="validation"), "pooled episode differ"),
    (lambda events, pooled: pooled["episodes"].clear(), "nonempty episode register"),
    (lambda events, pooled: events["episodes"][0]["candidates"].update(no_detected_attempt=False),
     "differ from attempts"),
])
def test_rejects_misaligned_inputs(change, message):
    events, pooled = _indexes(_episode(1, native=55, split="train"))
    change(events, pooled)
    with pytest.raises(ValueError, match=message):
        build_labels(events, pooled)


def test_rejects_video_overlap_between_splits():
    events, pooled = _indexes(_episode(1, native=55, split="train"),
                              _episode(2, native=55, split="validation"))
    pooled["episodes"][1]["video_sha256"] = pooled["episodes"][0]["video_sha256"]
    with pytest.raises(ValueError, match="video crosses splits"):
        build_labels(events, pooled)


def test_post_release_close_does_not_override_stable_placement():
    row = _episode(1, native=95, split="train", lifts=(20,), misses=(60,),
                   placement=(85, "stable_upright"))
    row["release_frame"] = 45
    arrays, _ = build_labels(*_indexes(row))
    assert arrays["target"][-1] == 2
    assert 1 not in arrays["target"]


def test_assessment_requires_separate_role_and_preserves_temporal_targets():
    events, pooled = _indexes(_episode(760, native=55, split="assessment"))
    events["role"] = pooled["role"] = "assessment"
    with pytest.raises(ValueError, match="requested role"):
        build_labels(events, pooled)
    arrays, summary = build_labels(events, pooled, role="assessment")
    np.testing.assert_array_equal(arrays["end"], [15, 25, 35, 45, 55])
    np.testing.assert_array_equal(arrays["target"], [0, -1, -1, -1, -1])
    np.testing.assert_array_equal(arrays["train"], [False] * 5)
    assert summary["scene_counts"] == {"assessment": 1}


def test_assessment_rejects_development_scene():
    events, pooled = _indexes(_episode(759, native=55, split="assessment"))
    events["role"] = pooled["role"] = "assessment"
    with pytest.raises(ValueError, match="scene or split"):
        build_labels(events, pooled, role="assessment")
