"""Plan, audit and index frozen Goal 2 feature caches for the scene expansion."""

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from .bottle_dynamics_cache import STRIDE, _clip_ends, _episode_pairs, audit_cache
from .bottle_oracle_cache import (
    FPS, FRAMES, FUTURE_OFFSET, LEADS, SIZE, _validate_row, clip_ranges, group_splits, write_json,
)
from .encoder import MODEL_ID, MODEL_REVISION
from .folder_cache import Video, _decoded_sha256, _read_clips, _sha256

ORIGINAL_COLLECTION_SHA256 = "1add7bc382e4d35a5913178346004ed52ecbd209f25245aaa194c4a94978e6db"
ORIGINAL_DEVELOPMENT_SHA256 = "977583d61305ce9334932d73b6d1419766e3790539f8ae2dfe9cc4ade3717c13"
ORIGINAL_FREEZE_SHA256 = "a5ebf8d3dfe5440963ebc4a23a746ae55642c5f000651eb21eecc85adae174cf"


def _manifest(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _group(scene):
    return f"goal2-scene-{scene:04d}"


def plan_chunk(chunk, role):
    """Derive a native cache plan from a sealed producer chunk."""
    split = {"development": "train", "test": "test"}[role]
    scene_range = {"train": range(200, 760), "test": range(760, 910)}[split]
    manifest_path = chunk / "manifest.jsonl"
    seal_path = chunk / "seal.json"
    seal = json.loads(seal_path.read_text())
    digest = _sha256(manifest_path)
    attempts = _manifest(manifest_path)
    scenes = seal["scenes"]
    if (seal["manifest_sha256"] != digest or seal["split"] != split
            or seal["attempts"] != len(attempts) or not scenes
            or sorted(set(scenes)) != scenes or any(scene not in scene_range for scene in scenes)):
        raise ValueError(f"producer seal or role differs: {chunk}")
    groups = {_group(scene): scene for scene in scenes}
    expected = {(group, attempt) for group in groups for attempt in range(5)}
    if len(attempts) != len(expected) or {(r["group_id"], r["attempt"]) for r in attempts} != expected:
        raise ValueError(f"producer chunk lacks complete scene attempts: {chunk}")

    rows = []
    exclusions = Counter()
    states = {}
    for row in sorted(attempts, key=lambda row: row["episode_id"]):
        _validate_row(row)
        group = row["group_id"]
        scene = groups[group]
        attempt = row["attempt"]
        state = states.setdefault(group, row["initial_state_sha256"])
        if (row["scene_id"] != scene or row["episode_id"] != f"{group}-attempt-{attempt}"
                or row["video_path"] != f"scene-{scene:04d}/attempt-{attempt}/full.mp4"
                or row["plan_sha256"] != seal["plan_sha256"] or row["initial_state_sha256"] != state):
            raise ValueError(f"producer attempt identity differs: {row['episode_id']}")
        release = row["release_frame"]
        label = row["upright_supported_at_2s"]
        event = None
        if release is None:
            exclusions["release_unobserved"] += 1
        elif label is None:
            exclusions["label_unmeasured"] += 1
        else:
            ranges = clip_ranges(release)
            if ranges.min() >= 0 and ranges.max() < row["frames_total"]:
                event = {"ranges": ranges.tolist()}
            else:
                exclusions["incomplete_clip_intersection"] += 1
        pair = _episode_pairs(row, event, split, dense=role == "development")
        if pair is not None:
            pair["shard"] = 0
            rows.append(pair)
    if len(set(states.values())) != len(groups):
        raise ValueError("initial state repeats in distinct scene groups")

    return {
        "schema_version": 1, "role": role, "smoke": False,
        "shard_count": 1, "clips_per_shard": [sum(len(_clip_ends(row)) for row in rows)],
        "encoder": MODEL_ID, "encoder_revision": MODEL_REVISION,
        "fps": FPS, "frames_per_clip": FRAMES, "stride_frames": STRIDE,
        "future_offset_frames": FUTURE_OFFSET, "lead_frames": list(LEADS),
        "collection_manifest_sha256": digest, "oracle_plan_sha256": None,
        "producer_plan_sha256": seal["plan_sha256"], "producer_seal_sha256": _sha256(seal_path),
        "scene_states": states, "attempts_total": len(attempts), "event_exclusions": dict(exclusions),
        "episodes": rows,
    }


def _prefix_hash(path, end):
    with TemporaryDirectory() as temporary:
        prefix = Path(temporary) / "prefix.mp4"
        subprocess.run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(path),
            "-map", "0:v:0", "-frames:v", str(end + 1), "-c:v", "copy", str(prefix),
        ], check=True)
        video = Video(prefix, Fraction(FPS), 0, None, end + 1, SIZE, SIZE)
        clips, _ = _read_clips(video, [(end - FRAMES + 1, end)], FRAMES, intra_only=True)
        return _decoded_sha256(clips[0])


def audit_chunk(part, footage, role):
    """Reconstruct the plan and rehash all arrays, then check causal RGB prefixes."""
    plan_path = part / "plan.json"
    planned = json.loads(plan_path.read_text())
    if planned != plan_chunk(footage, role):
        raise ValueError(f"cache plan differs from sealed producer chunk: {footage}")
    if not planned["episodes"]:
        return {"role": role, "plan_sha256": _sha256(plan_path), "shard_manifest_sha256": {}, "counts": {}}
    audit = audit_cache(plan_path, part, hash_tokens=True)
    shard = part / "shard-00"
    records = json.loads((shard / "cache.json").read_text())["episodes"]
    checked_labels = set()
    dense_prefix_checks = 0
    token_mean_error = 0.0
    for row in records:
        end_hash = dict(zip(row["clip_ends"], row["clip_sha256"], strict=True))
        ends = set()
        dense = row["dense_indices"]
        if dense and row["grasp_frame"] is None and not dense_prefix_checks:
            ends.update(row[key][i] for key in ("current_ends", "future_ends") for i in (dense[0], dense[-1]))
            dense_prefix_checks = len(ends)
        event = row["evaluation_indices"]
        if event and row["label"] not in checked_labels:
            ends.update(row["current_ends"][i] for i in event)
            pools = np.load(shard / row["current"], mmap_mode="r", allow_pickle=False)
            tokens = np.load(shard / row["tokens"], mmap_mode="r", allow_pickle=False)
            error = float(np.max(np.abs(tokens[event].mean(1, dtype=np.float32) - pools[event])))
            if not np.isfinite(error) or error > 0.001:
                raise ValueError(f"stored token mean differs: {row['episode_id']}")
            token_mean_error = max(token_mean_error, error)
            checked_labels.add(row["label"])
        for end in ends:
            if _prefix_hash(footage / row["video_path"], end) != end_hash[end]:
                raise ValueError(f"causal RGB prefix changed: {row['episode_id']} at frame {end}")
    return {**audit, "remuxed_dense_clips_matched": dense_prefix_checks,
            "remuxed_current_clips_matched": len(checked_labels) * len(LEADS),
            "labels_checked": sorted(checked_labels), "token_mean_max_abs_error": token_mean_error}


def _part(path, audit):
    shards = {Path(name).parent.name: digest for name, digest in audit["shard_manifest_sha256"].items()}
    if (_sha256(path / "plan.json") != audit["plan_sha256"]
            or any(_sha256(path / name / "cache.json") != digest for name, digest in shards.items())):
        raise ValueError(f"cache differs from its audit: {path}")
    return {"path": str(path.resolve()), "plan_sha256": audit["plan_sha256"], "shards_sha256": shards}


def build_index(original_manifest, original_development, root, role, count):
    if _sha256(original_manifest) != ORIGINAL_COLLECTION_SHA256:
        raise ValueError("original collection differs from frozen release")
    originals = _manifest(original_manifest)
    groups = group_splits(row["group_id"] for row in originals)
    states = {row["initial_state_sha256"] for row in originals}
    if len(states) != 200:
        raise ValueError("original scene register needs 200 distinct initial states")
    parts = []
    if role == "development":
        if count not in (140, 700):
            raise ValueError("development requires 140 or 700 training scenes")
        freeze = original_development / "cache-freeze.sha256"
        declared = dict(line.split(maxsplit=1) for line in freeze.read_text().splitlines())
        audit_path = original_development / "audit.json"
        old = json.loads(audit_path.read_text())
        entry = _part(original_development, old)
        if (_sha256(freeze) != ORIGINAL_FREEZE_SHA256 or entry["plan_sha256"] != ORIGINAL_DEVELOPMENT_SHA256
                or set(declared) != {_sha256(audit_path), *entry["shards_sha256"].values()}):
            raise ValueError("original development cache differs from frozen release")
        parts.append(entry)
        scenes = {split: sorted(group for group, name in groups.items() if name == split)
                  for split in ("train", "validation")}
        extra = {_group(scene) for scene in range(200, 760)} if count == 700 else set()
        scenes["train"].extend(sorted(extra))
    else:
        if role != "test" or count != 150:
            raise ValueError("test requires 150 fresh scenes")
        extra = {_group(scene) for scene in range(760, 910)}
        scenes = {"test": sorted(extra)}
        prior = json.loads((root / "development-index-700.json").read_text())
        if len(prior["scene_ids"]["train"]) != 700:
            raise ValueError("fresh test requires the complete development scene index")
        development_states = set()
        development_groups = set()
        for entry in prior["parts"][1:]:
            plan_path = Path(entry["path"]) / "plan.json"
            if _sha256(plan_path) != entry["plan_sha256"]:
                raise ValueError(f"development plan changed after release: {plan_path}")
            part_states = json.loads(plan_path.read_text())["scene_states"]
            development_groups.update(part_states)
            development_states.update(part_states.values())
        if development_groups != {_group(scene) for scene in range(200, 760)}:
            raise ValueError("fresh test requires all 560 original expansion scenes for overlap checks")
        states.update(development_states)

    found = set()
    producer_plans = set()
    if extra:
        for seal in sorted((root / role).glob("worker-*/part-*/seal.json")):
            path = seal.parent
            entry = _part(path, json.loads(seal.read_text()))
            plan = json.loads((path / "plan.json").read_text())
            membership = plan["scene_states"]
            if (plan["role"] != role or not membership.keys() <= extra or found & membership.keys()
                    or states.intersection(membership.values())):
                raise ValueError(f"split or initial-state overlap: {path}")
            found.update(membership)
            states.update(membership.values())
            producer_plans.add(plan["producer_plan_sha256"])
            if entry["shards_sha256"]:
                parts.append(entry)
    if found != extra or len(producer_plans) != bool(extra):
        raise ValueError(f"expected full scene coverage from one frozen collection plan; missing {sorted(extra - found)}")
    return {"role": role, "scene_ids": scenes, "parts": parts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "audit", "index"):
        command = modes.add_parser(name)
        command.add_argument("--role", choices=("development", "test"), required=True)
        command.add_argument("--output", type=Path, required=True)
        if name != "index":
            command.add_argument("footage", type=Path)
        if name == "audit":
            command.add_argument("part", type=Path)
        if name == "index":
            command.add_argument("original_manifest", type=Path)
            command.add_argument("original_development", type=Path)
            command.add_argument("root", type=Path)
            command.add_argument("count", type=int)
    args = parser.parse_args()
    if args.command == "plan":
        result = plan_chunk(args.footage, args.role)
    elif args.command == "audit":
        result = audit_chunk(args.part, args.footage, args.role)
    else:
        result = build_index(args.original_manifest, args.original_development, args.root, args.role, args.count)
    temporary = args.output.with_suffix(".tmp.json")
    write_json(temporary, result)
    try:
        args.output.hardlink_to(temporary)
    finally:
        temporary.unlink()


if __name__ == "__main__":
    main()
