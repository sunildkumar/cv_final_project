"""Pilot an observable grasp-attempt detector on the original development scenes."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

from .video.bottle_outcomes import FPS
from .video.collection import digest, write_json
from .video.server import write_rgb_video

DEVELOPMENT_SHA256 = "977583d61305ce9334932d73b6d1419766e3790539f8ae2dfe9cc4ade3717c13"
TIME_LIMITS = {"environment_time_limit", "collection_step_cap"}


@dataclass(frozen=True)
class DetectorConfig:
    near_m: float = 0.10
    withdraw_m: float = 0.15
    command_threshold: float = 0.5
    open_m: float = 0.025
    closure_delta_m: float = 0.003
    closure_lookback_frames: int = 4
    lift_m: float = 0.03
    confirmation_frames: int = 3


@dataclass
class Attempt:
    start_frame: int
    start_evidence: str
    min_distance_m: float
    min_opening_m: float
    max_rise_m: float = 0.0
    any_contact: bool = False
    bilateral_contact: bool = False
    lift_frame: int | None = None
    lift_confirmed_frame: int | None = None
    reset_frame: int | None = None
    reset_confirmed_frame: int | None = None
    reset_reason: str | None = None
    outcome: str = "unresolved"
    consecutive_misses_after: int | None = None


def frame_signals(observables, actions):
    """Transition action i affects frame i+1. Frame zero has no command."""
    bottle = np.asarray(observables["object_pos"])
    gripper = np.asarray(observables["gripper_pos"])
    opening = np.asarray(observables["gripper_opening"])
    left = np.asarray(observables["left_contact"])
    right = np.asarray(observables["right_contact"])
    actions = np.asarray(actions)
    n = len(bottle)
    if (
        n < 1 or bottle.shape != (n, 3) or gripper.shape != (n, 3)
        or opening.shape != (n,) or left.shape != (n,) or right.shape != (n,)
        or left.dtype.kind != "b" or right.dtype.kind != "b"
        or actions.shape != (n - 1, 7)
        or not all(np.isfinite(a).all() for a in (bottle, gripper, opening, actions))
    ):
        raise ValueError("invalid grasp telemetry shape, dtype or frame alignment")
    return {
        "command": np.r_[0., actions[:, 6]],
        "distance": np.linalg.norm(gripper - bottle, axis=1),
        "opening": opening,
        "left": left,
        "right": right,
        "height": bottle[:, 2],
    }


def detect_attempts(signals, config=DetectorConfig()):
    """Confirm attempts and their outcomes causally, retaining unresolved endings."""
    command, distance, opening, left, right, height = (
        signals[k] for k in ("command", "distance", "opening", "left", "right", "height")
    )
    closing = command >= config.command_threshold
    contact = left | right
    bilateral = left & right
    attempts = []
    active = None
    misses = 0
    for frame in range(1, len(command)):
        if active is None:
            previous = max(0, frame - config.closure_lookback_frames)
            fresh_contact = contact[frame] and not contact[frame - 1]
            has_closing_motion = opening[previous:frame].max() - opening[frame] >= config.closure_delta_m
            close_edge = not closing[frame - 1] and opening[frame - 1] >= config.open_m
            if not closing[frame] or (distance[frame] > config.near_m and not contact[frame]):
                continue
            if fresh_contact:
                evidence = "contact_during_close"
            elif has_closing_motion:
                evidence = "aperture_decrease"
            elif close_edge:
                evidence = "near_close_command"
            else:
                continue
            reference_height = float(height[max(0, frame - 1)])
            active = Attempt(frame, evidence, float(distance[frame]), float(opening[frame]))
            attempts.append(active)
            lift_run = reset_run = 0
        rise = float(height[frame] - reference_height)
        active.min_distance_m = min(active.min_distance_m, float(distance[frame]))
        active.min_opening_m = min(active.min_opening_m, float(opening[frame]))
        active.max_rise_m = max(active.max_rise_m, rise)
        active.any_contact |= bool(contact[frame])
        active.bilateral_contact |= bool(bilateral[frame])
        lift_run = lift_run + 1 if bilateral[frame] and rise >= config.lift_m - 1e-12 else 0
        if active.lift_frame is None and lift_run == config.confirmation_frames:
            active.lift_frame = frame - lift_run + 1
            active.lift_confirmed_frame = frame
            active.outcome = "lift"
            misses = 0
            active.consecutive_misses_after = misses
        reopened = command[frame] <= -config.command_threshold and opening[frame] >= config.open_m
        withdrew = distance[frame] >= config.withdraw_m
        reset_run = reset_run + 1 if not contact[frame] and (reopened or withdrew) else 0
        if reset_run == config.confirmation_frames:
            active.reset_frame = frame - reset_run + 1
            active.reset_confirmed_frame = frame
            active.reset_reason = "reopen" if reopened else "withdrawal"
            if active.lift_frame is None:
                active.outcome = "miss"
                misses += 1
                active.consecutive_misses_after = misses
            active = None
    return attempts


def comparison(attempts, *, native_end_frame, native_stop_reason):
    """Retain candidate event times and counterexamples for terminal-rule review."""
    lifts = [a.lift_confirmed_frame for a in attempts if a.outcome == "lift"]
    misses = [a for a in attempts if a.outcome == "miss"]
    later_lift = {
        a.reset_confirmed_frame: next((f for f in lifts if f > a.reset_confirmed_frame), None)
        for a in misses
    }
    three = [a.reset_confirmed_frame for a in misses if a.consecutive_misses_after == 3]
    unrecovered = [frame for frame, next_lift in later_lift.items() if next_lift is None]
    timeout = native_end_frame if native_stop_reason in TIME_LIMITS else None
    return {
        "three_misses_confirmed_frames": three,
        "three_misses_with_later_lift_frames": [f for f in three if later_lift[f] is not None],
        "first_observed_unrecovered_miss_frame": min(unrecovered, default=None),
        "native_time_limit_frame": timeout,
        "lift_after_native_time_limit_frame": None if timeout is None else next(
            (frame for frame in lifts if frame > timeout), None
        ),
        "miss_recoveries": [
            {"miss_confirmed_frame": frame, "later_lift_confirmed_frame": lift}
            for frame, lift in later_lift.items() if lift is not None
        ],
        "no_detected_attempt": not attempts,
    }


def _episode(collection_root, plan_row):
    video_path = (collection_root / plan_row["video_path"]).resolve()
    if not video_path.is_relative_to(collection_root) or video_path.name != "full.mp4":
        raise ValueError(f"invalid production video path: {video_path}")
    directory = video_path.parent
    receipt = json.loads((directory / "receipt.json").read_text())
    identity = ("episode_id", "group_id", "video_path", "video_sha256", "frames_total",
                "grasp_frame", "release_frame")
    if any(receipt[key] != plan_row[key] for key in identity) or receipt["fps"] != FPS:
        raise ValueError(f"collection receipt disagrees with development plan: {directory}")
    trajectory, observables = directory / "full-trajectory.npz", directory / "observables.npz"
    if (
        digest(trajectory) != receipt["trajectory_sha256"]
        or digest(observables) != receipt["observables_sha256"]
    ):
        raise ValueError(f"collection telemetry digest mismatch: {directory}")
    with np.load(trajectory, allow_pickle=False) as t, np.load(observables, allow_pickle=False) as a:
        signals = frame_signals(a, t["actions"])
        n = plan_row["frames_total"]
        if (
            len(signals["height"]) != n or t["timestamps"].shape != (n,)
            or not np.allclose(t["timestamps"], np.arange(n) / FPS, atol=1e-6, rtol=0)
            or not 0 < receipt["native_end_frame"] < n
        ):
            raise ValueError(f"collection frame timing mismatch: {directory}")
    return video_path, receipt, signals


def _record(row, receipt, signals, config):
    attempts = detect_attempts(signals, config)
    return {
        **{k: row[k] for k in ("episode_id", "group_id", "split", "video_path", "frames_total")},
        **{k: receipt[k] for k in ("noise_std", "native_end_frame", "native_stop_reason",
                                  "label_status", "grasp_frame", "release_frame")},
        "attempts": [asdict(a) for a in attempts],
        **comparison(attempts, native_end_frame=receipt["native_end_frame"],
                     native_stop_reason=receipt["native_stop_reason"]),
    }


def _review_categories(row):
    attempts = row["attempts"]
    categories = []
    if row["three_misses_with_later_lift_frames"]:
        categories.append("recovery_after_three_misses")
    if row["miss_recoveries"]:
        categories.append("recovery")
    if row["no_detected_attempt"]:
        categories.append("no_detected_attempt")
    if row["grasp_frame"] is not None and not any(a["outcome"] == "lift" for a in attempts):
        categories.append("legacy_lift_disagreement")
    if any(a["outcome"] == "unresolved" or (a["outcome"] == "miss" and a["any_contact"])
           for a in attempts):
        categories.append("ambiguous")
    if row["three_misses_confirmed_frames"]:
        categories.append("three_misses")
    if row["first_observed_unrecovered_miss_frame"] is not None:
        categories.append("unrecovered_miss")
    if any(a["outcome"] == "lift" for a in attempts):
        categories.append("lift")
    return categories or ["other"]


def select_review(rows, count):
    """Round-robin across observed categories and splits, preferring diverse scenes."""
    if count < 0 or count > len(rows):
        raise ValueError("review count outside audit membership")
    priority = (
        "recovery_after_three_misses", "recovery", "no_detected_attempt", "legacy_lift_disagreement",
        "ambiguous", "three_misses", "unrecovered_miss", "lift", "other",
    )
    ordered = sorted(rows, key=lambda r: hashlib.sha256(r["episode_id"].encode()).digest())
    buckets = {
        (category, split): [r for r in ordered if r["split"] == split and category in _review_categories(r)]
        for category in priority for split in ("validation", "train")
    }
    selected = []
    episodes, groups = set(), set()
    for distinct_scenes in (True, False):
        while len(selected) < count:
            before = len(selected)
            for (category, _), bucket in buckets.items():
                row = next((r for r in bucket if r["episode_id"] not in episodes
                            and (not distinct_scenes or r["group_id"] not in groups)), None)
                if row is None:
                    continue
                selected.append((row, category))
                episodes.add(row["episode_id"])
                groups.add(row["group_id"])
                if len(selected) == count:
                    return selected
            if len(selected) == before:
                break
    return selected


def render_review(video, output, row, signals, config):
    """Overlay the telemetry used by the detector, preserving the frame indices."""
    attempts = row["attempts"]
    n = row["frames_total"]
    events = {}
    for attempt in attempts:
        events[attempt["start_frame"]] = ("Close", "#ffd078")
        if attempt["lift_confirmed_frame"] is not None:
            events[attempt["lift_confirmed_frame"]] = ("Lift confirmed", "#8ddca9")
        if attempt["reset_confirmed_frame"] is not None:
            label = "Miss confirmed" if attempt["outcome"] == "miss" else "Reset"
            events[attempt["reset_confirmed_frame"]] = (label, "#ffa1a1")
    frames = []
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        if stream.average_rate != FPS:
            raise ValueError(f"incorrect source fps: {video}")
        for i, frame in enumerate(container.decode(stream)):
            if i >= n or frame.pts is None or abs(float(frame.pts * frame.time_base) - i / FPS) > 1e-4:
                raise ValueError(f"review footage does not align at frame {i}: {video}")
            rgb = frame.to_image()
            rgb = rgb.resize((384, 384))
            image = Image.new("RGB", (384, 530), "#18202a")
            image.paste(rgb, (0, 0))
            draw = ImageDraw.Draw(image)
            draw.text((10, 389), f"{row['episode_id']}  |  {row['split']}", fill="white")
            draw.text((10, 405), f"Frame {i:03d}  |  {i / FPS:05.2f}s  |  "
                      f"{'extension' if i > row['native_end_frame'] else 'native'}", fill="white")
            command = signals["command"][i]
            cmd = "close" if command >= config.command_threshold else (
                "open" if command <= -config.command_threshold else "neutral"
            )
            draw.text((10, 421), f"Cmd {cmd}  |  Gap {signals['opening'][i] * 1000:.0f} mm  |  "
                      f"Distance {signals['distance'][i] * 100:.1f} cm", fill="white")
            draw.text((10, 437), f"Contact L {int(signals['left'][i])} / R {int(signals['right'][i])}"
                      f"  |  Bottle Z {signals['height'][i] * 100:.1f} cm", fill="white")
            last_event = max((j for j in events if j <= i), default=None)
            if last_event is not None:
                label, color = events[last_event]
                draw.text((10, 453), f"{label} at frame {last_event}", fill=color)
            else:
                draw.text((10, 453), "Waiting for detected close", fill="#c1ccd9")
            draw.text((10, 469), row["label_status"].replace("_", " "), fill="#c1ccd9")
            draw.line((10, 495, 372, 495), fill="#77808c", width=2)
            scale = 362 / max(1, n - 1)
            for event_frame, (_, color) in events.items():
                x = 10 + int(event_frame * scale)
                draw.line((x, 489, x, 501), fill=color, width=2)
            x = 10 + int(row["native_end_frame"] * scale)
            draw.line((x, 486, x, 505), fill="#9acbfc")
            x = 10 + int(i * scale)
            draw.line((x, 485, x, 508), fill="white")
            draw.text((10, 513), "Close / Lift / Miss or reset / Native end", fill="#c1ccd9")
            frames.append(np.asarray(image))
    if len(frames) != n:
        raise ValueError(f"review footage length {len(frames)} differs from telemetry {n}: {video}")
    write_rgb_video(output, frames, FPS)


def _summary(rows):
    counts = Counter(episodes=len(rows))
    statuses = Counter()
    outcomes = Counter()
    for row in rows:
        statuses[row["label_status"]] += 1
        outcomes.update(a["outcome"] for a in row["attempts"])
        counts["no_detected_attempt"] += row["no_detected_attempt"]
        counts["attempt_count"] += len(row["attempts"])
        counts["episodes_with_lift"] += any(a["outcome"] == "lift" for a in row["attempts"])
        counts["episodes_with_unresolved_attempt"] += any(
            a["outcome"] == "unresolved" for a in row["attempts"]
        )
        counts["episodes_with_miss_recovery"] += bool(row["miss_recoveries"])
        counts["misses_with_later_lift"] += len(row["miss_recoveries"])
        counts["episodes_with_three_misses"] += bool(row["three_misses_confirmed_frames"])
        counts["episodes_with_recovery_after_three_misses"] += bool(
            row["three_misses_with_later_lift_frames"]
        )
        counts["episodes_with_unrecovered_miss"] += (
            row["first_observed_unrecovered_miss_frame"] is not None
        )
        counts["episodes_at_native_time_limit"] += row["native_time_limit_frame"] is not None
        counts["episodes_with_lift_after_time_limit"] += (
            row["lift_after_native_time_limit_frame"] is not None
        )
        counts["episodes_with_legacy_lift_disagreement"] += (
            (row["grasp_frame"] is not None) != any(a["outcome"] == "lift" for a in row["attempts"])
        )
    return {**counts, "collection_outcomes": dict(statuses), "attempt_outcomes": dict(outcomes)}


def _load_development(path):
    payload = path.read_bytes()
    plan_hash = hashlib.sha256(payload).hexdigest()
    if plan_hash != DEVELOPMENT_SHA256:
        raise ValueError("expected the original, full development cache plan")
    plan = json.loads(payload)
    rows = plan["episodes"]
    by_group = {}
    if plan["role"] != "development" or plan["smoke"] or not rows:
        raise ValueError("expected full development membership")
    if len({r["episode_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate development episode")
    for row in rows:
        group, split = row["group_id"], row["split"]
        if split not in {"train", "validation"} or by_group.setdefault(group, split) != split:
            raise ValueError("invalid development split or scene grouping")
    return plan_hash, rows


def run_audit(development_plan, collection_root, output, *, review_count=30):
    plan_hash, plan_rows = _load_development(development_plan)
    if not 0 <= review_count <= len(plan_rows):
        raise ValueError("review count outside audit membership")
    collection_root = collection_root.resolve()
    config = DetectorConfig()
    rows = []
    for plan_row in plan_rows:
        _, receipt, signals = _episode(collection_root, plan_row)
        rows.append(_record(plan_row, receipt, signals, config))
    selected = select_review(rows, review_count)
    review_rows = [{
        "episode_id": row["episode_id"], "split": row["split"], "category": category,
        "video": f"review/{row['episode_id']}.mp4",
        "human_attempt_frames": "", "human_lift_frames": "", "disagreement_notes": "",
    } for row, category in selected]
    result = {
        "schema_version": 1,
        "development_plan_sha256": plan_hash,
        "fps": FPS,
        "config": asdict(config),
        "total": _summary(rows),
        "by_split": {
            split: _summary([r for r in rows if r["split"] == split]) for split in ("train", "validation")
        },
        "episodes": rows,
        "review": review_rows,
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "audit.json", result)
    if selected:
        (output / "review").mkdir()
        plan_by_id = {row["episode_id"]: row for row in plan_rows}
        for (row, _), review in zip(selected, review_rows, strict=True):
            video, receipt, signals = _episode(collection_root, plan_by_id[row["episode_id"]])
            if digest(video) != receipt["video_sha256"]:
                raise ValueError(f"collection video digest mismatch: {video}")
            render_review(video, output / review["video"], row, signals, config)
        with (output / "review.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=review_rows[0].keys())
            writer.writeheader()
            writer.writerows(review_rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-plan", type=Path, required=True)
    parser.add_argument("--collection-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-count", type=int, default=30)
    args = parser.parse_args()
    result = run_audit(args.development_plan, args.collection_root, args.output,
                       review_count=args.review_count)
    print(json.dumps(result["total"], indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
