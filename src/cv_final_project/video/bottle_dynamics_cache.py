"""Cache fixed-horizon token-to-pool pairs for audited bottle videos."""

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from .bottle_oracle_cache import (
    FPS, FRAMES, FUTURE_OFFSET, LEADS, ROLES, SIZE, _load_encoder, _validate_row,
    clip_ranges, git_revision, group_splits, package_versions, write_json,
)
from .encoder import MODEL_ID, MODEL_REVISION
from .folder_cache import Video, _decoded_sha256, _read_clips, _sha256

STRIDE = 20
TOKEN_COUNT = 2048
WIDTH = 1024
ARRAYS = {
    "tokens": (np.dtype("float16"), (TOKEN_COUNT, WIDTH)),
    "current": (np.dtype("float32"), (WIDTH,)),
    "future": (np.dtype("float32"), (WIDTH,)),
}


def _episode_pairs(row, oracle, split, dense):
    dense_ends = range(FRAMES - 1, row["frames_total"] - FUTURE_OFFSET, STRIDE) if dense else ()
    evaluation_ends = [bound[1] for bound in oracle["ranges"][0]] if oracle else []
    current_ends = sorted(set(dense_ends) | set(evaluation_ends))
    if not current_ends:
        return None
    future_ends = [end + FUTURE_OFFSET for end in current_ends]
    if min(current_ends) < FRAMES - 1 or max(future_ends) >= row["frames_total"]:
        raise ValueError(f"clip end outside footage: {row['episode_id']}")
    index = {end: i for i, end in enumerate(current_ends)}
    return {
        "episode_id": row["episode_id"],
        "group_id": row["group_id"],
        "split": split,
        "video_path": row["video_path"],
        "video_sha256": row["video_sha256"],
        "frames_total": row["frames_total"],
        "grasp_frame": row.get("grasp_frame"),
        "release_frame": row["release_frame"],
        "label": row["upright_supported_at_2s"],
        "current_ends": current_ends,
        "future_ends": future_ends,
        "dense_indices": [index[end] for end in dense_ends],
        "evaluation_indices": [index[end] for end in evaluation_ends],
    }


def _clip_ends(episode):
    return sorted(set(episode["current_ends"]) | set(episode["future_ends"]))


def plan_role(collection, oracle, role, shards, *, smoke=False):
    """Freeze one role, mirroring every eligible event row from the oracle."""
    if shards < 1 or (smoke and role != "development"):
        raise ValueError("need a positive shard count and development-only smoke")
    groups = group_splits(row["group_id"] for row in collection)
    if groups != oracle["groups"] or len(collection) != oracle["attempts_total"]:
        raise ValueError("collection membership differs from the oracle")
    raw = {row["episode_id"]: row for row in collection}
    if len(raw) != len(collection):
        raise ValueError("duplicate collection episode")
    event = {
        row["episode_id"]: row for row in oracle["episodes"] if row["split"] in ROLES[role]
    }
    if event.keys() - raw.keys():
        raise ValueError("oracle episodes missing in the collection")
    selected = []
    for episode_id, row in sorted(raw.items()):
        split = groups[row["group_id"]]
        if split not in ROLES[role]:
            continue
        _validate_row(row)
        if row["plan_sha256"] != oracle["collection_plan_sha256"]:
            raise ValueError(f"collection plan identity mismatch: {episode_id}")
        release = row["release_frame"]
        label = row["upright_supported_at_2s"]
        ranges = clip_ranges(release) if release is not None and label is not None else None
        eligible = ranges is not None and ranges.min() >= 0 and ranges.max() < row["frames_total"]
        exact = event.get(episode_id)
        if eligible != (exact is not None):
            raise ValueError(f"oracle eligibility mismatch: {episode_id}")
        if exact is not None and (
            ranges.tolist() != exact["ranges"] or exact["label"] is not label or exact["split"] != split
            or any(exact[key] != row[key] for key in (
                "group_id", "release_frame", "video_path", "video_sha256", "frames_total",
            ))
        ):
            raise ValueError(f"oracle comparison row identity mismatch: {episode_id}")
        pairs = _episode_pairs(row, exact, split, role == "development")
        if pairs is not None:
            selected.append(pairs)
    if smoke:
        # Select one episode per observed status so the smoke exercises both
        # paths, including videos without detected contacts or measured labels.
        examples = {}
        for row in selected:
            key = row["split"], row["grasp_frame"] is not None, row["label"], bool(row["evaluation_indices"])
            examples.setdefault(key, row)
        selected = list(examples.values())
    if len(selected) < shards:
        raise ValueError("not enough selected episodes to fill all shards")
    loads = [0] * shards
    for row in sorted(selected, key=lambda row: (-len(_clip_ends(row)), row["episode_id"])):
        shard = min(range(shards), key=loads.__getitem__)
        row["shard"] = shard
        loads[shard] += len(_clip_ends(row))
    return {
        "schema_version": 1,
        "role": role,
        "smoke": smoke,
        "shard_count": shards,
        "clips_per_shard": loads,
        "encoder": MODEL_ID,
        "encoder_revision": MODEL_REVISION,
        "fps": FPS,
        "frames_per_clip": FRAMES,
        "stride_frames": STRIDE,
        "future_offset_frames": FUTURE_OFFSET,
        "lead_frames": LEADS,
        "episodes": sorted(selected, key=lambda row: row["episode_id"]),
    }


def _planned_rows(plan, shard):
    if not 0 <= shard < plan["shard_count"]:
        raise ValueError("shard is outside plan")
    rows = [row for row in plan["episodes"] if row["shard"] == shard]
    if not rows or any(row["split"] not in ROLES[plan["role"]] for row in rows):
        raise ValueError("shard is empty or crosses a role boundary")
    return rows


def _encode_episode(row, footage, output, index, encoder):
    import torch

    path = (footage / row["video_path"]).resolve()
    if not path.is_relative_to(footage):
        raise ValueError(f"video path escapes footage root: {path}")
    ends = _clip_ends(row)
    bounds = [(end - FRAMES + 1, end) for end in ends]
    video = Video(path, Fraction(FPS), 0, row["video_sha256"], row["frames_total"], SIZE, SIZE)
    clips, digest = _read_clips(video, bounds, FRAMES, intra_only=True)
    clip_digests = [_decoded_sha256(clip) for clip in clips]
    end_index = {end: i for i, end in enumerate(ends)}
    token_row = {end_index[end]: i for i, end in enumerate(row["current_ends"])}
    pooled = np.empty((len(ends), WIDTH), dtype=np.float32)
    filenames = {key: f"{index:04d}-{key}.npy" for key in ARRAYS}
    raw_tokens = np.lib.format.open_memmap(
        output / filenames["tokens"], mode="w+", dtype=np.float16,
        shape=(len(token_row), TOKEN_COUNT, WIDTH),
    )
    start = 0
    for batch in encoder.token_batches(clips):
        if batch.shape[1:] != (TOKEN_COUNT, WIDTH):
            raise ValueError(f"unexpected V-JEPA token shape {tuple(batch.shape)}")
        stop = start + len(batch)
        pooled[start:stop] = batch.float().mean(dim=1).cpu().numpy()
        retained = [i for i in range(start, stop) if i in token_row]
        if retained:
            tokens = batch[[i - start for i in retained]].to(torch.float16).cpu().numpy()
            if not np.isfinite(tokens).all():
                raise ValueError("token overflow in float16 storage")
            raw_tokens[[token_row[i] for i in retained]] = tokens
        start = stop
    if start != len(ends) or not np.isfinite(pooled).all():
        raise ValueError("incomplete or nonfinite clip embeddings")
    raw_tokens.flush()
    del raw_tokens
    for key in ("current", "future"):
        np.save(output / filenames[key], pooled[[end_index[end] for end in row[f"{key}_ends"]]])
    return {
        **row, **filenames,
        "decoded_video_sha256": digest,
        "clip_ends": ends,
        "clip_sha256": clip_digests,
        "sha256": {key: _sha256(output / filename) for key, filename in filenames.items()},
    }


def encode_shard(plan_path, footage, output, shard, encoder):
    plan = json.loads(plan_path.read_text())
    selected = _planned_rows(plan, shard)
    footage = footage.resolve()
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for i, row in enumerate(selected):
        records.append(_encode_episode(row, footage, output, i, encoder))
        if i == 0 or (i + 1) % 10 == 0 or i + 1 == len(selected):
            print(f"{plan['role']} shard {shard} encoded {i + 1}/{len(selected)}", flush=True)
    temp = output / "cache.tmp.json"
    write_json(temp, {
        "schema_version": 1,
        "role": plan["role"],
        "plan_sha256": _sha256(plan_path),
        "revision": git_revision(),
        "runtime": package_versions(),
        "shard_index": shard,
        "shard_count": plan["shard_count"],
        "episodes": records,
    })
    temp.replace(output / "cache.json")


def audit_cache(plan_path, root, *, hash_tokens=False):
    plan = json.loads(plan_path.read_text())
    plan_digest = _sha256(plan_path)
    counts = Counter()
    manifests = {}
    revisions = set()
    for shard in range(plan["shard_count"]):
        path = root / f"shard-{shard:02d}" / "cache.json"
        summary = json.loads(path.read_text())
        if (
            summary["plan_sha256"] != plan_digest or summary["role"] != plan["role"]
            or summary["shard_index"] != shard or summary["shard_count"] != plan["shard_count"]
        ):
            raise ValueError("cache shard and plan identity mismatch")
        manifests[str(path.relative_to(root))] = _sha256(path)
        revisions.add(summary["revision"])
        rows = _planned_rows(plan, shard)
        for row, record in zip(rows, summary["episodes"], strict=True):
            if any(record[key] != value for key, value in row.items()):
                raise ValueError(f"cache row identity mismatch: {row['episode_id']}")
            if (
                record["decoded_video_sha256"] != row["video_sha256"]
                or record["clip_ends"] != _clip_ends(row)
                or len(record["clip_sha256"]) != len(record["clip_ends"])
            ):
                raise ValueError(f"cache video proof mismatch: {row['episode_id']}")
            for key, (dtype, shape) in ARRAYS.items():
                payload = path.parent / record[key]
                x = np.load(payload, mmap_mode="r", allow_pickle=False)
                if x.shape != (len(row["current_ends"]), *shape) or x.dtype != dtype:
                    raise ValueError(f"cache shape or dtype mismatch: {payload}")
                if key != "tokens" or hash_tokens:
                    if _sha256(payload) != record["sha256"][key]:
                        raise ValueError(f"cache hash mismatch: {payload}")
            for key, count in {
                "episodes": 1, "dense": len(row["dense_indices"]),
                "evaluation": len(row["evaluation_indices"]),
                "unique_pairs": len(row["current_ends"]), "encoded_clips": len(record["clip_ends"]),
                "no_grasp_dense": len(row["dense_indices"]) if row["grasp_frame"] is None else 0,
            }.items():
                counts[row["split"], key] += count
    if len(revisions) != 1:
        raise ValueError("cache source revisions differ")
    return {
        "role": plan["role"], "plan_sha256": plan_digest,
        "shard_manifest_sha256": manifests, "source_revision": revisions.pop(),
        "token_payloads_rehashed": hash_tokens,
        "counts": {
            split: {key: count for (name, key), count in counts.items() if name == split}
            for split in ROLES[plan["role"]]
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("collection", type=Path)
    plan.add_argument("oracle_plan", type=Path)
    plan.add_argument("output", type=Path)
    plan.add_argument("--role", choices=ROLES, required=True)
    plan.add_argument("--shards", type=int, required=True)
    plan.add_argument("--smoke", action="store_true")
    encode = commands.add_parser("encode")
    encode.add_argument("plan", type=Path)
    encode.add_argument("footage", type=Path)
    encode.add_argument("output", type=Path)
    encode.add_argument("--shard", type=int, required=True)
    encode.add_argument("--batch-size", type=int, default=4)
    audit = commands.add_parser("audit")
    audit.add_argument("plan", type=Path)
    audit.add_argument("root", type=Path)
    audit.add_argument("output", type=Path)
    audit.add_argument("--hash-tokens", action="store_true")
    args = parser.parse_args()
    if args.command == "plan":
        collection = [json.loads(line) for line in args.collection.read_text().splitlines() if line.strip()]
        oracle = json.loads(args.oracle_plan.read_text())
        source_digest = _sha256(args.collection)
        if oracle["collection_manifest_sha256"] != source_digest:
            raise ValueError("collection manifest differs from the oracle")
        membership = plan_role(collection, oracle, args.role, args.shards, smoke=args.smoke)
        membership["collection_manifest_sha256"] = source_digest
        membership["oracle_plan_sha256"] = _sha256(args.oracle_plan)
        write_json(args.output, membership)
    elif args.command == "encode":
        import torch

        encoder = _load_encoder(args.batch_size)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            encode_shard(args.plan, args.footage, args.output, args.shard, encoder)
    else:
        write_json(args.output, audit_cache(args.plan, args.root, hash_tokens=args.hash_tokens))


if __name__ == "__main__":
    main()
