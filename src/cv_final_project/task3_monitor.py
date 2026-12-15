"""Provisional Gemini failure onset supervision and rollout alert evaluation."""

from collections import defaultdict
from decimal import Decimal
import json
import math
from pathlib import Path

import numpy as np
import torch

from .libero_train import average_precision
from .task3_metrics import classification


def monitor_rows(rows, labels_path, *, smoke=False, subset=False):
    """Bind annotations to exact videos. Unresolved timeouts have no timing supervision."""
    by_id = {r["episode_id"]: r for r in rows}
    labels = {}
    for line in Path(labels_path).read_text().splitlines():
        label = json.loads(line)
        episode = label["episode_id"]
        if subset and episode not in by_id:
            continue
        row = by_id[episode]
        if smoke and row["split"] != "train":
            continue
        if episode in labels or row["ever_success"]:
            raise ValueError(f"duplicate or non-timeout annotation for {episode}")
        if (label["scene_id"] != row["scene_id"] or label["video_sha256"] != row["video_sha256"]
                or label["split"].replace("validation", "val") != row["split"]):
            raise ValueError(f"annotation identity mismatch for {episode}")
        frame, onset = label["onset_frame"], label["onset"]
        if frame is None:
            if onset is not None:
                raise ValueError("inconsistent null onset")
        elif (type(frame) is not int or not 0 <= frame < row["frames"] or label["outcome"] != "failure"
              or not isinstance(onset, (float, int)) or not math.isfinite(onset)
              or onset < 0 or frame != math.ceil(Decimal(str(onset)) * row["fps"])):
            raise ValueError(f"invalid onset for {episode}")
        labels[episode] = label

    if not smoke and set(labels) != {r["episode_id"] for r in rows if not r["ever_success"]}:
        raise ValueError("production requires an annotation row for every timeout")
    pilot_scenes = sorted({by_id[e]["scene_id"] for e in labels})
    held_back = set(pilot_scenes[::5])
    result = []
    for row in rows:
        split = row["split"]
        if smoke:
            if split != "train" or row["scene_id"] not in pilot_scenes:
                continue
            split = "val" if row["scene_id"] in held_back else "train"
        label = labels.get(row["episode_id"])
        if not row["ever_success"] and (label is None or label["onset_frame"] is None):
            continue
        result.append(dict(row, split=split, onset=label["onset"] if label else None,
                           onset_frame=label["onset_frame"] if label else None))
    return result


def monitor_targets(row):
    cutoffs = torch.arange(15, row["frames"], 16)
    frame = row["onset_frame"]
    target = cutoffs + (row.get("horizon_frames") or 0)
    positive = target >= frame if frame is not None else torch.zeros_like(cutoffs, dtype=torch.bool)
    active = cutoffs < row["frames"] - 1
    return torch.stack((positive, active & (target < row["frames"])), dim=1).float()


def balance(sequences):
    """Give each class half the mass and each trajectory within a class equal mass."""
    for s in sequences:
        s["weights"] = torch.zeros_like(s["y"])
    for label in (0, 1):
        masks = [s["valid"] & (s["y"] == label) for s in sequences]
        count = sum(bool(mask.any()) for mask in masks)
        if not count:
            raise ValueError("monitor requires both classes")
        per_episode = len(sequences) / (2 * count)
        for s, mask in zip(sequences, masks, strict=True):
            if mask.any():
                s["weights"][mask] = per_episode / int(mask.sum())


def group_scores(windows, scores):
    groups = defaultdict(list)
    for (episode, frame, _, _), score in zip(windows, scores, strict=True):
        groups[episode].append((frame, float(score)))
    return groups


def alert_threshold(windows, scores, onsets):
    """Smallest float64 boundary meeting the 5% validation successful-rollout cap."""
    groups = group_scores(windows, scores)
    peaks = sorted((max(s for _, s in groups[e]) for e, onset in onsets.items() if onset is None),
                   reverse=True)
    if not peaks:
        raise ValueError("need successful validation episodes")
    return float(np.nextafter(np.float64(peaks[len(peaks) // 20]), np.inf))


def timing_controls(windows, scores, onsets):
    """Compare ranking before any dropout and within common elapsed times."""
    labels = np.asarray([w[2] for w in windows])
    frames = np.asarray([w[1] for w in windows])
    success = np.asarray([onsets[w[0]] is None for w in windows])
    early = frames <= 191
    result = {"common_prefix_windows": int(early.sum()), "common_prefix_positives": int(labels[early].sum())}
    if labels[early].any():
        result["common_prefix_ap"] = average_precision(labels[early], scores[early])
    matched = {}
    for frame in np.unique(frames):
        mask = frames == frame
        y = labels[mask]
        if not success[mask].any() or not y.any():
            continue
        matched[str(frame)] = dict(ap=average_precision(y, scores[mask]), prevalence=float(y.mean()),
                                   windows=len(y), positives=int(y.sum()))
    result["matched_cutoffs"] = len(matched)
    if matched:
        result["matched_time_ap"] = float(np.mean([m["ap"] for m in matched.values()]))
    return result, matched


def monitor_metrics(windows, scores, onsets, threshold):
    """Any post-onset crossing counts for coverage. Strict coverage requires a clean first alert."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray([w[2] for w in windows])
    metrics = classification(labels, scores, threshold)
    groups = group_scores(windows, scores)
    if set(groups) != set(onsets):
        raise ValueError("missing rollout predictions")
    events = {}
    for episode, onset in onsets.items():
        alerts = sorted(frame / 20 for frame, score in groups[episode] if score >= threshold)
        first = alerts[0] if alerts else None
        detected = next((t for t in alerts if onset is not None and t >= onset), None)
        events[episode] = dict(onset=onset, first_alert=first, first_post_onset=detected,
                               premature=onset is not None and first is not None and first < onset,
                               delay=None if detected is None else detected - onset)
    good = [e for e in events.values() if e["onset"] is None]
    failed = [e for e in events.values() if e["onset"] is not None]
    if not good or not failed:
        raise ValueError("need successes and timed failures")
    delays = np.array([e["delay"] if e["delay"] is not None else np.inf for e in failed])
    alarmed = sum(e["first_alert"] is not None for e in good)
    premature = sum(e["premature"] for e in failed)
    strict = sum(e["delay"] is not None and not e["premature"] for e in failed)
    detected = int(np.isfinite(delays).sum())
    no_opportunity = sum(onset is not None and max(frame for frame, _ in groups[e]) / 20 < onset
                         for e, onset in onsets.items())
    metrics.update(no_post_onset_clip=no_opportunity, successes=len(good), failures=len(failed), false_alarms=alarmed,
                   success_false_alarm_rate=alarmed / len(good), pre_onset_alarms=premature,
                   pre_onset_alarm_rate=premature / len(failed), detected=detected,
                   missed=len(failed) - detected, coverage=detected / len(failed),
                   strict_coverage=strict / len(failed), within_1s=float(np.mean(delays <= 1 + 1e-9)),
                   within_3s=float(np.mean(delays <= 3 + 1e-9)),
                   restricted_delay_3s=float(np.minimum(delays, 3).mean()))
    if detected:
        metrics["median_detected_delay"] = float(np.median(delays[np.isfinite(delays)]))
    timing, matched = timing_controls(windows, scores, onsets)
    metrics.update(timing)
    return metrics, events, matched

def forecast_metrics(windows, scores, onsets, threshold, horizon_frames):
    """First alerts are evaluated at observation time against unrounded onset."""
    labels = np.asarray([w[2] for w in windows])
    scores = np.asarray(scores, dtype=float)
    metrics = classification(labels, scores, threshold)
    timing, matched = timing_controls(windows, scores, onsets)
    metrics.update(timing)
    before = np.asarray([onsets[e] is None or Decimal(f) < Decimal(str(onsets[e])) * 20
                         for e, f, *_ in windows])
    y = labels[before]
    metrics.update(preonset_windows=len(y), preonset_positives=int(y.sum()))
    if y.any():
        metrics["preonset_ap"] = average_precision(y, scores[before])
    counts = dict(too_early=0, timely=0, late=0, missed=0, false_alarms=0)
    events = {}
    groups = group_scores(windows, scores)
    if set(groups) != set(onsets):
        raise ValueError("missing rollout predictions")
    for episode, onset in onsets.items():
        frame = min((f for f, score in groups[episode] if score >= threshold), default=None)
        first = None if frame is None else frame / 20
        lead = None
        if onset is None:
            counts["false_alarms"] += first is not None
        elif frame is None:
            counts["missed"] += 1
        else:
            delta = Decimal(str(onset)) * 20 - frame
            lead = float(delta / 20)
            counts["too_early" if delta > horizon_frames else "timely" if delta > 0 else "late"] += 1
        events[episode] = dict(onset=onset, first_alert=first, lead=lead)
    successes = sum(t is None for t in onsets.values())
    metrics.update(counts, successes=successes, failures=len(events) - successes,
                   success_false_alarm_rate=counts["false_alarms"] / successes)
    return metrics, events, matched
