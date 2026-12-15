"""Inventory observable event candidates without assigning a terminal rule."""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .bottle_grasp_audit import DetectorConfig, _episode, comparison, detect_attempts
from .bottle_scale_data import NEW_TRAIN
from .video import bottle_outcomes
from .video.bottle_oracle_cache import group_splits, write_json
from .video.bottle_raw_plan import DEVELOPMENT_INDEX_SHA256
from .video.collection import digest

DETECTOR = DetectorConfig(near_m=0.15, withdraw_m=0.20)


def _load_rows(path, sha256):
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != sha256:
        raise ValueError("raw inventory plan SHA-256 differs")
    plan = json.loads(payload)
    if (plan["schema_version"] != 1 or plan["role"] != "development"
            or plan["index_sha256"] != DEVELOPMENT_INDEX_SHA256 or plan["fps"] != bottle_outcomes.FPS):
        raise ValueError("expected the released development raw inventory")
    original = group_splits(f"goal2-scene-{i:04d}" for i in range(200))
    groups = {group: split for group, split in original.items() if split != "test"}
    groups.update(dict.fromkeys(NEW_TRAIN, "train"))
    expected = {(f"{group}-attempt-{attempt}", group, split)
                for group, split in groups.items() for attempt in range(5)}
    rows = plan["episodes"]
    actual = {(r["episode_id"], r["group_id"], r["split"]) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError("raw plan episode register differs from the 3,650 development attempts")
    if len({r["video_path"] for r in rows}) != len(rows):
        raise ValueError("raw plan contains a repeated video path")
    return sorted(rows, key=lambda row: row["episode_id"])


def _matches(key, stored, computed):
    # arccos may round differently across CPUs. All event decisions stay exact.
    if key == "tilt_at_assessment_deg" and stored is not None and computed is not None:
        return math.isclose(stored, computed, rel_tol=0, abs_tol=1e-10)
    return stored == computed


def _read_episode(row):
    video = Path(row["video_path"])
    if not video.is_absolute() or video.resolve(strict=True) != video:
        raise ValueError(f"expected a resolved absolute source path: {video}")
    source = video.parents[2]
    scene = int(row["group_id"].removeprefix("goal2-scene-"))
    attempt = int(row["episode_id"].rsplit("-", 1)[1])
    relative = f"scene-{scene:04d}/attempt-{attempt}/full.mp4"
    if video.relative_to(source).as_posix() != relative:
        raise ValueError(f"source path does not match the planned scene and attempt: {video}")

    directory = video.parent
    receipt = json.loads((directory / "receipt.json").read_text())
    if receipt["scene_id"] != scene or receipt["attempt"] != attempt:
        raise ValueError(f"receipt scene or attempt differs: {directory}")
    # The original audit accepts a collection root and a receipt-relative video.
    _, checked_receipt, signals = _episode(source, {
        **row, "video_path": relative,
        "grasp_frame": receipt["grasp_frame"], "release_frame": receipt["release_frame"],
    })
    if checked_receipt != receipt:
        raise ValueError(f"collection receipt changed during audit: {directory}")

    native_path = directory / "native" / "receipt.json"
    if digest(native_path) != receipt["native_receipt_sha256"]:
        raise ValueError(f"native receipt digest differs: {native_path}")
    native = json.loads(native_path.read_text())
    if any(native[key] != receipt[key] for key in ("episode_id", "plan_sha256", "fps")) or (
        native["steps"], native["frames"], native["stop_reason"]
    ) != (receipt["native_end_frame"], receipt["native_end_frame"] + 1, receipt["native_stop_reason"]):
        raise ValueError(f"native boundary differs from the collection receipt: {native_path}")

    with np.load(directory / "observables.npz", allow_pickle=False) as observables:
        placement = bottle_outcomes.label(observables)
    if any(not _matches(key, receipt[key], value) for key, value in placement.items()):
        raise ValueError(f"frozen placement labels differ from audited telemetry: {directory}")
    return receipt, signals


def _candidate_row(row, receipt, signals):
    attempts = detect_attempts(signals, DETECTOR)
    native = receipt["native_end_frame"]
    reason = receipt["native_stop_reason"]
    candidates = comparison(attempts, native_end_frame=native, native_stop_reason=reason)
    missed = [a.reset_confirmed_frame for a in attempts if a.outcome == "miss"]
    recovered = {a["miss_confirmed_frame"] for a in candidates["miss_recoveries"]}
    assessment = receipt["assessment_frame"]
    status = receipt["label_status"]
    measured = receipt["upright_supported_at_2s"]
    tip = receipt["post_release_tip_frame"]
    terminal_tip = None
    if status == "tip":
        if tip is None or assessment is None or tip + 2 > assessment:
            raise ValueError(f"tip has no confirmation by assessment: {row['episode_id']}")
        terminal_tip = {"onset_frame": tip, "confirmed_frame": tip + 2}
    return {
        **{key: row[key] for key in ("episode_id", "group_id", "split", "frames_total")},
        **{key: receipt[key] for key in (
            "scene_id", "attempt", "label_status", "native_end_frame", "native_stop_reason",
            "grasp_frame", "release_frame", "release_confirmation_frame", "assessment_frame",
        )},
        "last_observed_frame": row["frames_total"] - 1,
        "attempts": [asdict(a) for a in attempts],
        "candidates": {
            **candidates,
            "confirmed_tip": terminal_tip,
            "assessed_placement": None if measured is None else {
                "frame": assessment, "outcome": status, "stable_upright": measured,
            },
            "confirmed_miss_frames": missed,
            "unrecovered_miss_frames": [frame for frame in missed if frame not in recovered],
            "unresolved_attempt_start_frames": [a.start_frame for a in attempts if a.outcome == "unresolved"],
        },
    }


def build_inventory(plan_path, sha256):
    rows = [_candidate_row(row, *_read_episode(row)) for row in _load_rows(plan_path, sha256)]
    counts = {}
    for split in ("train", "validation", "total"):
        subset = [row for row in rows if split == "total" or row["split"] == split]
        events = [row["candidates"] for row in subset]
        counts[split] = {
            "episodes": len(subset),
            "label_status": dict(Counter(row["label_status"] for row in subset)),
            "confirmed_tips": sum(event["confirmed_tip"] is not None for event in events),
            "misses_with_later_lift": sum(len(event["miss_recoveries"]) for event in events),
            "unrecovered_misses": sum(len(event["unrecovered_miss_frames"]) for event in events),
            "episodes_no_detected_attempt": sum(event["no_detected_attempt"] for event in events),
            "episodes_with_unresolved_attempt": sum(bool(event["unresolved_attempt_start_frames"]) for event in events),
            "episodes_at_native_time_limit": sum(event["native_time_limit_frame"] is not None for event in events),
        }
    return {
        "schema_version": 1, "role": "development", "candidate_only": True,
        "raw_plan_sha256": sha256, "source_index_sha256": DEVELOPMENT_INDEX_SHA256,
        "fps": bottle_outcomes.FPS, "grasp_detector": asdict(DETECTOR),
        "counts": counts, "episodes": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inventory = build_inventory(args.plan, args.sha256)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        path = Path(temporary) / "events.json"
        write_json(path, inventory)
        args.output.hardlink_to(path)
    print(json.dumps(inventory["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
