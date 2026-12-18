"""Build first-event streaming targets against the continuous pooled cache."""

from collections import Counter
from dataclasses import asdict

import numpy as np

from .bottle_grasp_audit import DetectorConfig, TIME_LIMITS
from .bottle_raw_loader import STRIDE_FRAMES, _digest, _string
from .bottle_stream import StreamEpisode, Target, TerminalEvent, stream_windows
from .video.bottle_oracle_cache import FPS, FRAMES, FUTURE_OFFSET

SPLITS = ("train", "validation")
CLASSES = ("continue", "fail", "complete", "unknown")
ASSESSMENT_OUTCOMES = {"stable_upright", "tip", "off_target_drop", "unstable_placement"}
DETECTOR = DetectorConfig(near_m=0.15, withdraw_m=0.20)


def _frame(value, last, label):
    if type(value) is not int or not 0 <= value <= last:
        raise ValueError(f"invalid frame for {label}: {value}")
    return value


def _episode_map(index):
    rows = index.get("episodes")
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty episode register")
    episodes = {_string(row, "episode_id"): row for row in rows}
    if len(episodes) != len(rows):
        raise ValueError("duplicate episode in register")
    return episodes


def _first_terminal(row):
    """Use all observed telemetry to rule out later recovery from a miss."""
    episode_id = row["episode_id"]
    last = row["last_observed_frame"]
    candidates = row["candidates"]
    confirmed_misses = []
    confirmed_lifts = []
    attempts = row["attempts"]
    for attempt in attempts:
        outcome = attempt["outcome"]
        if outcome == "miss":
            confirmed_misses.append(_frame(attempt["reset_confirmed_frame"], last, episode_id))
        elif outcome == "lift":
            confirmed_lifts.append(_frame(attempt["lift_confirmed_frame"], last, episode_id))
        elif outcome != "unresolved":
            raise ValueError(f"unknown grasp attempt outcome: {episode_id}")

    last_lift = max(confirmed_lifts, default=-1)
    unrecovered = [frame for frame in confirmed_misses if frame >= last_lift]
    first_miss = min(unrecovered, default=None)
    no_attempt = not attempts
    if (confirmed_misses != candidates["confirmed_miss_frames"]
            or unrecovered != candidates["unrecovered_miss_frames"]
            or first_miss != candidates["first_observed_unrecovered_miss_frame"]
            or candidates["no_detected_attempt"] is not no_attempt):
        raise ValueError(f"grasp event candidates differ from attempts: {episode_id}")

    # List order breaks ties between failures. Failure takes precedence over success.
    events = []
    tip = candidates["confirmed_tip"]
    if tip is not None:
        onset = _frame(tip["onset_frame"], last, episode_id)
        confirmed = _frame(tip["confirmed_frame"], last, episode_id)
        if confirmed != onset + DETECTOR.confirmation_frames - 1:
            raise ValueError(f"invalid tip confirmation: {episode_id}")
        events.append(TerminalEvent(confirmed, Target.FAIL, "tip"))
    # Re-closing after a release cannot be a failed initial pickup.
    release = row["release_frame"]
    if first_miss is not None and (release is None or first_miss < release):
        events.append(TerminalEvent(first_miss, Target.FAIL, "unrecovered_miss"))
    assessment = candidates["assessed_placement"]
    if assessment is not None:
        frame = _frame(assessment["frame"], last, episode_id)
        outcome = assessment["outcome"]
        stable = outcome == "stable_upright"
        if (outcome not in ASSESSMENT_OUTCOMES or outcome != row["label_status"]
                or frame != row["assessment_frame"] or assessment["stable_upright"] is not stable):
            raise ValueError(f"inconsistent assessed placement: {episode_id}")
        events.append(TerminalEvent(frame, Target.COMPLETE if stable else Target.FAIL, outcome))
    terminal = min(events, key=lambda event: (event.frame, event.target), default=None)
    return terminal, len(confirmed_misses) - len(unrecovered)


def _record_window(coverage, target, has_future):
    availability = "matched" if has_future else "missing_future"
    coverage[target][availability] += 1


def _coverage():
    return {label: {"matched": 0, "missing_future": 0} for label in CLASSES}


def build_labels(events: dict, pooled: dict, horizon_frames: int = FUTURE_OFFSET, *, role="development"):
    """Return pooled row indices, targets and an audit of their eligibility.

    Align by episode and exact clip endpoint. Observations strictly precede
    the first terminal event, including when it occurs after native rollout.
    With no event, observations and known horizons end at the native boundary.
    """
    if role not in ("development", "assessment"):
        raise ValueError("unknown labeling role")
    splits = SPLITS if role == "development" else ("assessment",)
    if role == "assessment" and pooled.get("role") != role:
        raise ValueError("expected explicit assessment cache role")
    if type(horizon_frames) is not int or horizon_frames <= 0:
        raise ValueError("horizon must be a positive integer frame count")
    if (type(events.get("schema_version")) is not int or events["schema_version"] != 1
            or events.get("role") != role or events.get("candidate_only") is not True
            or events.get("fps") != FPS or events.get("grasp_detector") != asdict(DETECTOR)):
        raise ValueError("expected the 15 cm event inventory for the requested role")
    if (type(pooled.get("schema_version")) is not int or pooled["schema_version"] != 1
            or pooled.get("frames_per_clip") != FRAMES or pooled.get("stride_frames") != STRIDE_FRAMES):
        raise ValueError("expected the continuous pooled cache grid")
    plan_digest = _digest(events, "raw_plan_sha256")
    if plan_digest != _digest(pooled, "plan_sha256"):
        raise ValueError("event inventory and pooled cache use different raw plans")

    annotated = _episode_map(events)
    cached = _episode_map(pooled)
    if cached.keys() != annotated.keys():
        raise ValueError("event inventory and pooled cache episode registers differ")

    scene_splits = {split: set() for split in splits}
    scenes, videos = {}, {}
    trajectories = []
    rows_by_episode = {}
    outcomes = {}
    offset = 0
    event_counts = {split: Counter() for split in splits}
    censoring = {split: Counter() for split in splits}
    outcome_coverage = {split: {} for split in splits}
    for index, (episode_id, cache) in enumerate(cached.items()):
        annotation = annotated[episode_id]
        group = _string(cache, "group_id")
        split = cache["split"]
        total = cache["frames_total"]
        scene = annotation["scene_id"]
        if any(cache[key] != annotation[key] for key in ("group_id", "split", "frames_total")):
            raise ValueError(f"event inventory and pooled episode differ: {episode_id}")
        if (split not in splits or type(scene) is not int or scene < 0
                or group != f"goal2-scene-{scene:04d}"
                or (role == "assessment" and not 760 <= scene <= 909)):
            raise ValueError(f"invalid development scene or split: {episode_id}")
        video = _digest(cache, "video_sha256")
        if scenes.setdefault(scene, split) != split or videos.setdefault(video, split) != split:
            raise ValueError(f"scene or video crosses splits: {episode_id}")
        scene_splits[split].add(group)
        if type(total) is not int or total < FRAMES or annotation["last_observed_frame"] != total - 1:
            raise ValueError(f"invalid observed footage: {episode_id}")
        native = _frame(annotation["native_end_frame"], total - 1, episode_id)

        ends = cache["ends"]
        expected_ends = range(FRAMES - 1, total, STRIDE_FRAMES)
        stop = offset + len(expected_ends)
        if (not isinstance(ends, list) or len(ends) != len(expected_ends)
                or any(type(end) is not int or end != expected
                       for end, expected in zip(ends, expected_ends))
                or type(cache["row_start"]) is not int or cache["row_start"] != offset
                or type(cache["row_stop"]) is not int or cache["row_stop"] != stop):
            raise ValueError(f"invalid pooled row span or clip grid: {episode_id}")
        rows_by_episode[episode_id] = (index, scene, dict(zip(ends, range(offset, stop), strict=True)))
        offset = stop

        terminal, recovered = _first_terminal(annotation)
        observed_frames = total if terminal is not None else native + 1
        trajectories.append(StreamEpisode(episode_id, group, observed_frames, native, terminal))
        counts = event_counts[split]
        counts["episodes"] += 1
        counts["misses_with_later_lift"] += recovered
        counts["episodes_with_miss_recovery"] += bool(recovered)
        outcomes[episode_id] = terminal.subtype if terminal else "censored"
        counts[outcomes[episode_id]] += 1
        if outcomes[episode_id] not in outcome_coverage[split]:
            outcome_coverage[split][outcomes[episode_id]] = _coverage()
        audit = censoring[split]
        if terminal is not None:
            audit["terminal_or_later_observations_excluded"] += sum(end >= terminal.frame for end in ends)
            audit["post_native_observations_included"] += sum(native < end < terminal.frame for end in ends)
            audit["post_native_observations_excluded"] += sum(end > native and end >= terminal.frame
                                                               for end in ends)
            counts["terminal_events_after_native_end"] += terminal.frame > native
        else:
            audit["post_native_observations_excluded"] += sum(end > native for end in ends)
            timeout = annotation["native_stop_reason"] in TIME_LIMITS
            audit["episodes_at_native_time_limit" if timeout else "episodes_at_other_native_end"] += 1
            audit["episodes_with_no_detected_attempt"] += annotation["candidates"]["no_detected_attempt"]

    coverage = {split: _coverage() for split in splits}
    fields = ("current", "future", "target", "train", "scene", "end", "episode")
    data = {field: [] for field in fields}
    for window in stream_windows(trajectories, scene_splits, horizon_frames=horizon_frames,
                                 stride_frames=STRIDE_FRAMES, assessment=role == "assessment"):
        index, scene, rows = rows_by_episode[window.episode_id]
        end = window.current_clip[2]
        future = rows.get(window.future_clip[2], -1)
        target = int(window.target) if window.target is not None else -1
        for field, value in zip(fields, (rows[end], future, target, window.split == "train",
                                         scene, end, index), strict=True):
            data[field].append(value)
        label = CLASSES[target]
        outcome = outcomes[window.episode_id]
        _record_window(coverage[window.split], label, future >= 0)
        outcome_counts = outcome_coverage[window.split][outcome]
        _record_window(outcome_counts, label, future >= 0)
        censoring[window.split]["unknown_horizon_observations"] += target < 0

    arrays = {field: np.asarray(values, dtype=bool if field == "train" else np.int64)
              for field, values in data.items()}
    summary = {
        "horizon_frames": horizon_frames,
        "fps": FPS,
        "stride_frames": STRIDE_FRAMES,
        "frames_per_clip": FRAMES,
        "raw_plan_sha256": plan_digest,
        "scene_counts": {split: len(scenes) for split, scenes in scene_splits.items()},
        "event_counts": {split: dict(counts) for split, counts in event_counts.items()},
        "coverage_by_split": coverage,
        "outcome_coverage_by_split": outcome_coverage,
        "censoring": {split: dict(counts) for split, counts in censoring.items()},
        "matched_class_counts": {
            split: {label: coverage[split][label]["matched"] for label in CLASSES[:len(Target)]}
            for split in splits
        },
    }
    return arrays, summary
