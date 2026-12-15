"""Audit expanded pooled features and publish exact 40-frame event targets."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .bottle_raw_events import DETECTOR, _candidate_row, _read_episode
from .bottle_raw_loader import RawTokenCache
from .bottle_stream_labels import CLASSES, _first_terminal, build_labels
from .video.bottle_scale3_cache import PROTOCOL, digest, read, write_json

LEGACY_POOLED = "7b95873b46fc4aa5c6acbe10a086537087fad8dd8f193c066d7b088229fae49f"
LEGACY_EVENTS = "b1aa132168bea65c94ff803a619035cf4adb5e6d226eb1454abc28d3ae0ab85b"
HORIZON = 40


def audit_pooled(stage, plan, pooled):
    raw_index = stage / "index.json"
    if Path(pooled["raw_index"]).resolve() != raw_index or pooled["raw_index_sha256"] != digest(raw_index):
        raise ValueError("pooled view does not reference this exact raw cache")
    raw = RawTokenCache(raw_index, expected_plan_sha256=pooled["plan_sha256"])
    raw_episodes = raw.episodes
    arrays = {}
    for kind in ("global", "4x4"):
        entry = pooled["representations"][kind]
        path = stage / "pooled" / entry["path"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"pooled payload differs: {path}")
        arrays[kind] = np.load(path, mmap_mode="r", allow_pickle=False)
        width = 1024 if kind == "global" else 16 * 1024
        if arrays[kind].dtype != np.float32 or arrays[kind].shape != (sum(len(e.ends) for e in raw_episodes), width):
            raise ValueError(f"incorrect pooled geometry: {path}")

    samples = []
    maximum = {"global": 0., "4x4": 0.}
    cohorts = {f"{split}/{cohort}": [] for split in ("train", "validation")
               for cohort in ("legacy-development", "scale3")}
    for original, row, episode in zip(plan["episodes"], pooled["episodes"], raw_episodes, strict=True):
        for key in ("episode_id", "group_id", "split", "video_sha256", "frames_total"):
            if row[key] != original[key] or row[key] != getattr(episode, key):
                raise ValueError(f"pooled identity differs: {episode.episode_id}")
        if row["ends"] != original["ends"] or row["ends"] != list(episode.ends) or row["raw_tokens_sha256"] != episode.sha256:
            raise ValueError(f"pooled endpoint or raw digest differs: {episode.episode_id}")
        key = f"{row['split']}/{original['cohort']}"
        cohorts[key].append(row)
    for cohort, rows in cohorts.items():
        for episode in (rows[0], rows[len(rows) // 2], rows[-1]):
            for end in (episode["ends"][0], episode["ends"][-1]):
                index = episode["row_start"] + episode["ends"].index(end)
                tokens = raw.tokens(episode["episode_id"], end).reshape(8, 16, 16, 1024)
                # Compare to direct FP64 means, independently slicing the spatial grid.
                reference = {
                    "global": tokens.mean(axis=(0, 1, 2), dtype=np.float64),
                    "4x4": np.concatenate([
                        tokens[:, y:y+4, x:x+4].mean(axis=(0, 1, 2), dtype=np.float64)
                        for y in range(0, 16, 4) for x in range(0, 16, 4)
                    ]),
                }
                for kind, expected in reference.items():
                    actual = arrays[kind][index]
                    maximum[kind] = max(maximum[kind], float(np.max(np.abs(actual - expected))))
                    if not np.allclose(actual, expected, atol=1e-5, rtol=1e-5):
                        raise ValueError(f"pooled parity failed: {episode['episode_id']} {end} {kind}")
                samples.append(dict(cohort=cohort, episode=episode["episode_id"], end=end))
    return dict(samples=samples, max_absolute_error=maximum, atol=1e-5, rtol=1e-5)


def label_register(labels, episodes):
    keys = {}
    for episode, end, target, future in zip(
            labels["episode"], labels["end"], labels["target"], labels["future"], strict=True):
        row = episodes[episode]
        key = row["episode_id"], int(end)
        if key in keys:
            raise ValueError(f"duplicate event target: {key}")
        keys[key] = int(target), bool(future >= 0)
    return keys


def align(stage, legacy_pooled_path, legacy_events_path):
    output = stage / "alignment"
    if output.exists():
        raise FileExistsError(output)
    pooled_path = stage / "pooled/index.json"
    pooled = read(pooled_path)
    plan_path = stage / "plan.json"
    plan_sha = digest(plan_path)
    plan = read(plan_path, pooled["plan_sha256"])
    if plan["protocol"] != PROTOCOL:
        raise ValueError("unexpected development cache")
    legacy_pooled = read(legacy_pooled_path, LEGACY_POOLED)
    legacy_events = read(legacy_events_path, LEGACY_EVENTS)
    pooled_audit = audit_pooled(stage, plan, pooled)
    rows = [_candidate_row(row, *_read_episode(row)) for row in plan["episodes"]]
    events = dict(schema_version=1, role="development", candidate_only=True, raw_plan_sha256=plan_sha,
                  source_index_sha256=plan["index_sha256"], fps=plan["fps"],
                  grasp_detector=asdict(DETECTOR), episodes=rows)
    old_events = {row["episode_id"]: row for row in legacy_events["episodes"]}
    if len(old_events) != 3650 or any(row != old_events[row["episode_id"]]
                                  for row in rows if row["episode_id"] in old_events):
        raise ValueError("legacy event candidate replay differs")
    labels, coverage = build_labels(events, pooled, HORIZON)
    old_labels, _ = build_labels(legacy_events, legacy_pooled, HORIZON)
    legacy_keys = label_register(old_labels, legacy_pooled["episodes"])
    keys = label_register(labels, pooled["episodes"])
    if {key: value for key, value in keys.items() if key[0] in old_events} != legacy_keys:
        raise ValueError("legacy 40-frame eligibility or label changed")

    coverage_cohort = {}
    keyed = {row["episode_id"]: row for row in plan["episodes"]}
    for (episode, _), (target, available) in keys.items():
        row = keyed[episode]
        counts = coverage_cohort.setdefault(f"{row['split']}/{row['cohort']}", Counter())
        label = CLASSES[target]
        counts[f"{label}/{'matched' if available else 'missing_future'}"] += 1
    event_cohort, terminal_cohort = {}, {}
    for row in rows:
        episode = keyed[row["episode_id"]]
        key = f"{episode['split']}/{episode['cohort']}"
        event_cohort.setdefault(key, Counter())[row["label_status"]] += 1
        terminal, _ = _first_terminal(row)
        terminal_cohort.setdefault(key, Counter())[terminal.subtype if terminal else "censored"] += 1

    with TemporaryDirectory(dir=stage) as temporary:
        work = Path(temporary)
        write_json(work / "events.json", events)
        np.savez(work / "labels-h40.npz", **labels)
        legacy_scene_ids = {split: sorted({
            row["group_id"] for row in legacy_events["episodes"] if row["split"] == split
        }) for split in ("train", "validation")}
        write_json(work / "audit.json", dict(
            plan_sha256=plan_sha, raw_index_sha256=digest(stage / "index.json"),
            pooled_index_sha256=digest(pooled_path), events_sha256=digest(work / "events.json"),
            labels_sha256=digest(work / "labels-h40.npz"), legacy_scene_ids=legacy_scene_ids,
            legacy_labels_replayed=len(legacy_keys),
            pooled_audit=pooled_audit, cohort_window_coverage=coverage_cohort,
            cohort_rollout_outcomes=event_cohort, cohort_terminals=terminal_cohort,
            label_coverage=coverage,
        ))
        work.rename(output)
    print(digest(output / "audit.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("legacy_pooled", type=Path)
    parser.add_argument("legacy_events", type=Path)
    args = parser.parse_args()
    align(args.stage.resolve(strict=True), args.legacy_pooled, args.legacy_events)
