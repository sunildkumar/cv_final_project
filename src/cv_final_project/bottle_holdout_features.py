"""Enroll the separately released PAPER-07 assessment and extract frozen features."""

import argparse
from dataclasses import asdict
from fractions import Fraction
import json
from pathlib import Path
from time import monotonic

import numpy as np

from .bottle_raw_events import DETECTOR, _candidate_row, _read_episode, _load_rows
from .bottle_raw_loader import pool_tokens
from .bottle_stream_labels import build_labels
from .video.bottle_oracle_cache import FPS, FRAMES, SIZE, write_json
from .video.bottle_raw_encode import STRIDE, _encoded_tokens, make_encoder
from .video.bottle_scale_cache import _manifest, plan_chunk
from .video.folder_cache import Video, _package_versions, _sha256

WIDTH = 1024
DEVELOPMENT_PLAN = "7f65a8a6b5df112d098ecb777cd06b5776863d6d54be7465d4fcf64fdc05dc60"
DEVELOPMENT_LABELS = "ddc860d77396267e76f31ee5fb1efac71f8a89a78974e96b9b64722362d36844"


def read(path):
    return json.loads(path.read_text())


def enroll(producer, development_plan, stage, freeze, release):
    development = _load_rows(development_plan, DEVELOPMENT_PLAN)
    existing = {row["video_sha256"] for row in development}
    rows, seals, states = [], [], set()
    for seal in sorted((producer / "test").glob("worker-*/part-*/seal.json")):
        chunk = seal.parent
        validated = plan_chunk(chunk, "test")
        current_states = set(validated["scene_states"].values())
        if states & current_states:
            raise ValueError("duplicate physical reset identity across assessment shards")
        states.update(current_states)
        seals.append({"path": str(seal), "sha256": _sha256(seal),
                      "manifest_sha256": validated["collection_manifest_sha256"]})
        for row in _manifest(chunk / "manifest.jsonl"):
            path = (chunk / row["video_path"]).resolve(strict=True)
            if not path.is_relative_to(chunk) or _sha256(path) != row["video_sha256"]:
                raise ValueError(f"assessment video identity mismatch: {path}")
            if row["video_sha256"] in existing:
                raise ValueError("assessment video overlaps development or another attempt")
            existing.add(row["video_sha256"])
            rows.append({**{key: row[key] for key in ("episode_id", "group_id", "frames_total", "video_sha256")},
                         "split": "assessment", "video_path": str(path),
                         "ends": list(range(FRAMES - 1, row["frames_total"], STRIDE))})
    rows.sort(key=lambda row: row["episode_id"])
    expected = [f"goal2-scene-{scene:04d}-attempt-{attempt}" for scene in range(760, 910) for attempt in range(5)]
    if [row["episode_id"] for row in rows] != expected or len(states) != 150:
        raise ValueError("assessment enrollment is not exactly 150 scenes and five attempts each")
    write_json(stage / "plan.json", {"schema_version": 1, "role": "assessment", "fps": FPS,
                                      "development_plan_sha256": DEVELOPMENT_PLAN, "seals": seals,
                                      "freeze_sha256": _sha256(freeze), "release_sha256": _sha256(release),
                                      "episodes": rows})
    return roster(stage, rows)


def roster(stage, rows):
    plan_sha = _sha256(stage / "plan.json")
    events = {"schema_version": 1, "role": "assessment", "candidate_only": True,
              "raw_plan_sha256": plan_sha, "fps": FPS, "grasp_detector": asdict(DETECTOR),
              "episodes": [_candidate_row(row, *_read_episode(row)) for row in rows]}
    write_json(stage / "events.json", events)
    offset, episodes = 0, []
    for row in rows:
        stop = offset + len(row["ends"])
        episodes.append({**row, "row_start": offset, "row_stop": stop})
        offset = stop
    index = {"schema_version": 1, "role": "assessment", "plan_sha256": plan_sha,
             "frames_per_clip": FRAMES, "stride_frames": STRIDE, "episodes": episodes}
    labels, summary = build_labels(events, index, role="assessment")
    np.savez(stage / "labels.npz", **labels)
    write_json(stage / "label-summary.json", summary)
    write_json(stage / "grid.json", index)
    matched = (labels["target"] >= 0) & (labels["future"] >= 0)
    register = []
    for i in np.flatnonzero(matched):
        episode = episodes[int(labels["episode"][i])]
        register.append({**{key: int(labels[key][i]) for key in ("scene", "end", "target", "current", "future")},
                         **{key: episode[key] for key in ("episode_id", "video_path", "video_sha256", "frames_total")},
                         "attempt": int(episode["episode_id"].rsplit("-", 1)[1])})
    write_json(stage / "roster.json", register)


def _pool(video, ends, encoder, *, latest=False):
    return np.stack([pool_tokens(tokens, "4x4") for tokens in _encoded_tokens(video, ends, encoder, latest=latest)])


def extract(stage, output, shard, shards):
    import torch

    start = monotonic()
    index = read(stage / "grid.json")
    register = read(stage / "roster.json")
    repeated = {}
    for i, row in enumerate(register):
        repeated.setdefault(row["episode_id"], []).append((row["end"], i))
    jobs = index["episodes"][shard::shards]
    total = sum(len(row["ends"]) for row in jobs)
    count = sum(len(repeated.get(row["episode_id"], [])) for row in jobs)
    ordinary = np.lib.format.open_memmap(output / "spatial.npy", mode="w+", dtype=np.float32, shape=(total, 16 * WIDTH))
    repeat = np.lib.format.open_memmap(output / "repeated.npy", mode="w+", dtype=np.float32, shape=(count, 16 * WIDTH))
    ordinary_rows, repeat_rows = [], []
    encoder = make_encoder()
    for job, row in enumerate(jobs, 1):
        video = Video(Path(row["video_path"]), Fraction(FPS), 0, row["video_sha256"], row["frames_total"], SIZE, SIZE)
        positions = list(range(row["row_start"], row["row_stop"]))
        if positions:
            ordinary[len(ordinary_rows):len(ordinary_rows) + len(positions)] = _pool(video, row["ends"], encoder)
            ordinary_rows.extend(positions)
        selected = repeated.get(row["episode_id"], [])
        if selected:
            ends, positions = zip(*selected, strict=True)
            repeat[len(repeat_rows):len(repeat_rows) + len(positions)] = _pool(video, list(ends), encoder, latest=True)
            repeat_rows.extend(positions)
        if job % 25 == 0 or job == len(jobs):
            print(f"episodes {job}/{len(jobs)}, ordinary {len(ordinary_rows)}, repeated {len(repeat_rows)}", flush=True)
    ordinary.flush()
    repeat.flush()
    np.save(output / "positions.npy", np.array(ordinary_rows, dtype=np.int64))
    np.save(output / "repeated_positions.npy", np.array(repeat_rows, dtype=np.int64))
    write_json(output / "cache.json", {"shard": shard, "shards": shards,
               "grid_sha256": _sha256(stage / "grid.json"), "roster_sha256": _sha256(stage / "roster.json"),
               "files": {name: _sha256(output / name) for name in ("positions.npy", "repeated_positions.npy", "spatial.npy", "repeated.npy")},
               "runtime": _package_versions(), "seconds": monotonic() - start,
               "peak_allocated_bytes": torch.cuda.max_memory_allocated()})


def combine(stage, workers):
    index, register = read(stage / "grid.json"), read(stage / "roster.json")
    total = index["episodes"][-1]["row_stop"]
    receipts = [read(worker / "cache.json") for worker in workers]
    if sorted(receipt["shard"] for receipt in receipts) != list(range(len(workers))):
        raise ValueError("incomplete or duplicate extraction shards")
    for worker, receipt in zip(workers, receipts, strict=True):
        if (receipt["shards"] != len(workers) or receipt["grid_sha256"] != _sha256(stage / "grid.json")
                or receipt["roster_sha256"] != _sha256(stage / "roster.json")):
            raise ValueError("extraction plan differs")
        for name, expected in receipt["files"].items():
            if _sha256(worker / name) != expected:
                raise ValueError(f"shard payload identity differs: {worker / name}")
    for directory, size, positions, filename, dest in (
        (stage / "pooled", total, "positions.npy", "spatial.npy", "spatial_4x4.npy"),
        (stage / "repeated", len(register), "repeated_positions.npy", "repeated.npy", "spatial.npy"),
    ):
        directory.mkdir()
        spatial = np.lib.format.open_memmap(directory / dest, mode="w+", dtype=np.float32, shape=(size, 16 * WIDTH))
        global_means = np.lib.format.open_memmap(directory / "global.npy", mode="w+", dtype=np.float32, shape=(size, WIDTH))
        seen = np.zeros(size, dtype=bool)
        for worker in workers:
            rows = np.load(worker / positions, allow_pickle=False)
            data = np.load(worker / filename, mmap_mode="r", allow_pickle=False)
            if (len(np.unique(rows)) != len(rows) or np.any(rows < 0) or np.any(rows >= size)
                    or np.any(seen[rows]) or data.shape != (len(rows), 16 * WIDTH) or data.dtype != np.float32):
                raise ValueError("invalid extracted row membership or shape")
            for start in range(0, len(rows), 128):
                part = data[start:start + 128]
                selected = rows[start:start + 128]
                if not np.isfinite(part).all():
                    raise ValueError("nonfinite pooled features")
                spatial[selected] = part
                global_means[selected] = part.reshape(-1, 16, WIDTH).mean(axis=1, dtype=np.float32)
            seen[rows] = True
        if not seen.all():
            raise ValueError("missing feature rows")
        spatial.flush()
        global_means.flush()
        reps = {key: {"path": path, "shape": [size, width], "dtype": "float32", "sha256": _sha256(directory / path)}
                for key, path, width in (("global", "global.npy", WIDTH), ("4x4", dest, 16 * WIDTH))}
        write_json(directory / "index.json", {**index, "representations": reps} if directory.name == "pooled"
                   else {"role": "assessment", "roster_sha256": _sha256(stage / "roster.json"), "representations": reps})


def development(raw, event_path, pilot):
    from .bottle_paper_cache import INDEX, verify

    events = read(verify(event_path, "b1aa132168bea65c94ff803a619035cf4adb5e6d226eb1454abc28d3ae0ab85b"))
    index = read(verify(raw / "pooled/index.json", INDEX))
    labels, _ = build_labels(events, index)
    with np.load(verify(pilot / "labels.npz", DEVELOPMENT_LABELS), allow_pickle=False) as expected:
        for key, array in labels.items():
            np.testing.assert_array_equal(array, expected[key])
    print(f"Development parity: {len(labels['target'])} exact label rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    enrollment = subs.add_parser("enroll")
    for name in ("producer", "development_plan", "stage", "freeze", "release"):
        enrollment.add_argument(name, type=Path)
    extraction = subs.add_parser("extract")
    extraction.add_argument("stage", type=Path)
    extraction.add_argument("output", type=Path)
    extraction.add_argument("shard", type=int)
    extraction.add_argument("shards", type=int)
    merger = subs.add_parser("combine")
    merger.add_argument("stage", type=Path)
    merger.add_argument("workers", type=Path, nargs="+")
    parity = subs.add_parser("development")
    parity.add_argument("raw", type=Path)
    parity.add_argument("events", type=Path)
    parity.add_argument("pilot", type=Path)
    args = parser.parse_args()
    if args.mode == "enroll":
        from .bottle_paper_receipt import read_receipt, write_once

        read_receipt(args.freeze)
        release = read_receipt(args.release)
        if (release.get("scenes") != list(range(760, 910))
                or release.get("freeze_sha256") != _sha256(args.freeze) or not release.get("authorization")):
            raise ValueError("PAPER-07 fresh release receipt required")
        args.stage.mkdir()
        write_once(args.stage / "started.json", {"freeze_sha256": _sha256(args.freeze),
                                                "release_sha256": _sha256(args.release), "role": "assessment"})
        enroll(args.producer.resolve(), args.development_plan, args.stage, args.freeze, args.release)
    elif args.mode == "extract":
        extract(args.stage, args.output, args.shard, args.shards)
    elif args.mode == "combine":
        combine(args.stage, args.workers)
    else:
        development(args.raw, args.events, args.pilot)


if __name__ == "__main__":
    main()
