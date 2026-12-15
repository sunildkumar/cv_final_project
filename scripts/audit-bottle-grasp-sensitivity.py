"""Compare four proximity settings for the development-only bottle grasp audit."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from cv_final_project.bottle_grasp_audit import (
    FPS,
    DetectorConfig,
    _episode,
    _load_development,
    comparison,
    detect_attempts,
    write_json,
)

NEAR_CM = (10, 12, 15, 20)
WITHDRAW_MARGIN_CM = 5
APERTURE_MOTION_THRESHOLD_M = .02


def configs():
    base = DetectorConfig()
    return {
        cm: replace(base, near_m=cm / 100, withdraw_m=max(base.withdraw_m, (cm + WITHDRAW_MARGIN_CM) / 100))
        for cm in NEAR_CM
    }


def episode_result(row, receipt, signals, settings):
    """Use the full observed timeline and preserve native-boundary metadata."""
    closing = signals["command"] >= DetectorConfig().command_threshold
    has_close = bool(closing.any())
    distance = signals["distance"]
    minimum_m = float(distance.min())
    minimum_during_close_m = float(distance[closing].min()) if has_close else None
    aperture_range_m = float(np.ptp(signals["opening"]))
    proximity = {
        "has_close_command": has_close,
        "aperture_range_m": aperture_range_m,
        "aperture_motion_gt_2cm": aperture_range_m > APERTURE_MOTION_THRESHOLD_M,
        "min_distance_m": minimum_m,
        "min_distance_during_close_m": minimum_during_close_m,
        "closest_frame": int(np.argmin(distance)),
        "closest_during_close_frame": int(np.flatnonzero(closing)[np.argmin(distance[closing])])
        if has_close else None,
        "within_cm_any_frame": [cm for cm in NEAR_CM if minimum_m <= cm / 100],
        "within_cm_during_close": [
            cm for cm in NEAR_CM if has_close and minimum_during_close_m <= cm / 100
        ],
    }
    native_end = receipt["native_end_frame"]
    stop_reason = receipt["native_stop_reason"]
    by_near_cm = {}
    for cm, config in settings.items():
        attempts = detect_attempts(signals, config)
        by_near_cm[str(cm)] = {
            "attempts": [asdict(attempt) for attempt in attempts],
            **comparison(attempts, native_end_frame=native_end, native_stop_reason=stop_reason),
        }
    baseline = by_near_cm[str(NEAR_CM[0])]
    return {
        **{k: row[k] for k in ("episode_id", "group_id", "split", "video_path", "frames_total", "grasp_frame")},
        "label_status": receipt["label_status"],
        "noise_std": receipt["noise_std"],
        "native_end_frame": native_end,
        "native_stop_reason": stop_reason,
        "proximity": proximity,
        "first_detected_at_near_cm": next(
            (cm for cm in settings if not by_near_cm[str(cm)]["no_detected_attempt"]), None
        ),
        "changed_from_10cm_at_near_cm": [
            cm for cm in settings if by_near_cm[str(cm)] != baseline
        ],
        "by_near_cm": by_near_cm,
    }


def summarize(rows, near_cm):
    """Episode counts use the cohort denominator; miss counts use confirmed attempts."""
    records = [row["by_near_cm"][str(near_cm)] for row in rows]
    no_attempt = [row["proximity"] for row, record in zip(rows, records, strict=True)
                  if record["no_detected_attempt"]]
    attempts = [attempt for record in records for attempt in record["attempts"]]
    misses = sum(a["outcome"] == "miss" for a in attempts)
    recoveries = sum(len(r["miss_recoveries"]) for r in records)
    baseline_missing = [row["by_near_cm"]["10"]["no_detected_attempt"] for row in rows]
    return {
        "episodes": len(rows),
        "episodes_with_any_attempt": len(rows) - len(no_attempt),
        "episodes_with_attempt_added_vs_10cm": sum(
            lacked and not record["no_detected_attempt"]
            for lacked, record in zip(baseline_missing, records, strict=True)
        ),
        "episodes_with_attempt_removed_vs_10cm": sum(
            not lacked and record["no_detected_attempt"]
            for lacked, record in zip(baseline_missing, records, strict=True)
        ),
        "episodes_with_lift": sum(any(a["outcome"] == "lift" for a in r["attempts"]) for r in records),
        "episodes_with_miss": sum(any(a["outcome"] == "miss" for a in r["attempts"]) for r in records),
        "episodes_with_miss_and_later_lift": sum(bool(r["miss_recoveries"]) for r in records),
        "episodes_with_unrecovered_miss": sum(
            r["first_observed_unrecovered_miss_frame"] is not None for r in records
        ),
        "episodes_with_three_misses": sum(bool(r["three_misses_confirmed_frames"]) for r in records),
        "episodes_with_three_misses_and_later_lift": sum(
            bool(r["three_misses_with_later_lift_frames"]) for r in records
        ),
        "three_miss_events": sum(len(r["three_misses_confirmed_frames"]) for r in records),
        "three_miss_events_with_later_lift": sum(len(r["three_misses_with_later_lift_frames"]) for r in records),
        "attempts": len(attempts),
        "attempts_with_lift": sum(a["outcome"] == "lift" for a in attempts),
        "unresolved_attempts": sum(a["outcome"] == "unresolved" for a in attempts),
        "confirmed_misses": misses,
        "confirmed_misses_with_later_lift": recoveries,
        "confirmed_misses_without_observed_later_lift": misses - recoveries,
        "no_detected_attempt": {
            "episodes": len(no_attempt),
            "has_close_command": sum(r["has_close_command"] for r in no_attempt),
            "aperture_motion_gt_2cm": sum(r["aperture_motion_gt_2cm"] for r in no_attempt),
            "has_close_command_and_aperture_motion_gt_2cm": sum(
                r["has_close_command"] and r["aperture_motion_gt_2cm"] for r in no_attempt
            ),
            "within_cm_any_frame": {
                str(cm): sum(cm in r["within_cm_any_frame"] for r in no_attempt) for cm in NEAR_CM
            },
            "within_cm_during_close": {
                str(cm): sum(cm in r["within_cm_during_close"] for r in no_attempt) for cm in NEAR_CM
            },
        },
    }


def run_audit(development_plan, collection_root, output):
    plan_hash, plan_rows = _load_development(development_plan)
    root = collection_root.resolve()
    settings = configs()
    episodes = []
    for row in plan_rows:
        _, receipt, signals = _episode(root, row)
        episodes.append(episode_result(row, receipt, signals, settings))
    summaries = {}
    for split in ("overall", "train", "validation"):
        rows = episodes if split == "overall" else [r for r in episodes if r["split"] == split]
        cohorts = {
            "all": rows,
            "original_missed_lift": [r for r in rows if r["grasp_frame"] is None],
            "original_lift": [r for r in rows if r["grasp_frame"] is not None],
        }
        summaries[split] = {
            cohort: {str(cm): summarize(members, cm) for cm in settings}
            for cohort, members in cohorts.items()
        }
    result = {
        "schema_version": 1,
        "development_plan_sha256": plan_hash,
        "fps": FPS,
        "aperture_motion_threshold_m": APERTURE_MOTION_THRESHOLD_M,
        "configs_by_near_cm": {str(cm): asdict(config) for cm, config in settings.items()},
        "summaries": summaries,
        "episodes": episodes,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-plan", type=Path, required=True)
    parser.add_argument("--collection-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_audit(args.development_plan, args.collection_root, args.output)
    print(f"Audited {len(result['episodes'])} development episodes at {len(NEAR_CM)} proximity settings")


if __name__ == "__main__":
    main()
