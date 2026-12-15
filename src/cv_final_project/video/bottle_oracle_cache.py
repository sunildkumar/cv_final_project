"""Freeze event-aligned clip membership and cache separately by data role."""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from .encoder import FrozenVJEPAEncoder, MODEL_ID, MODEL_REVISION
from .folder_cache import Video, _decoded_sha256, _embeddings, _read_clips, _sha256

FPS = 20
FRAMES = 16
LEADS = (4, 8, 16, 32, 40)
FUTURE_OFFSET = 40
LABEL_OFFSET = 40
SPLIT_SEED = 2026
ROLES = {"development": ("train", "validation"), "test": ("test",)}
SIZE = 256
CAMERA = "agentview canonical RGB 256x256"


def write_json(path, value):
    with Path(path).open("x") as output:
        json.dump(value, output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")


def package_versions():
    packages = {}
    for name in ("numpy", "torch", "transformers", "av"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return packages


def git_revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def clip_ranges(release):
    """Return [arm, lead, bound] inclusive frame ranges."""
    current = np.asarray([release - lead for lead in LEADS])
    ends = np.stack([current, current + FUTURE_OFFSET])
    return np.stack([ends - FRAMES + 1, ends], axis=-1)


def group_splits(groups):
    ordered = sorted(
        set(groups),
        key=lambda group: (hashlib.sha256(f"{SPLIT_SEED}:{group}".encode()).digest(), group),
    )
    return {
        group: "train" if i < len(ordered) * 70 // 100 else
        "validation" if i < len(ordered) * 85 // 100 else "test"
        for i, group in enumerate(ordered)
    }


def _validate_row(row):
    for key in ("episode_id", "group_id", "video_path"):
        if not isinstance(row[key], str) or not row[key]:
            raise ValueError(f"expected nonempty {key}")
    path = Path(row["video_path"])
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"expected relative video path: {path}")
    if row["fps"] != FPS or row["camera"] != CAMERA:
        raise ValueError(f"expected 20 Hz {CAMERA}")
    for key in ("video_sha256", "initial_state_sha256", "plan_sha256"):
        if not isinstance(row[key], str) or not re.fullmatch(r"[a-f0-9]{64}", row[key]):
            raise ValueError(f"expected {key}")
    for key in ("first_frame", "last_frame", "frames_total"):
        if type(row[key]) is not int or row[key] < 0:
            raise ValueError(f"invalid {key}")
    if row["first_frame"] != 0 or row["frames_total"] != row["last_frame"] + 1:
        raise ValueError("expected a zero-indexed contiguous video")
    release = row["release_frame"]
    if release is not None and (
        type(release) is not int or not 0 <= release <= row["last_frame"]
    ):
        raise ValueError("release frame outside video")
    label = row["upright_supported_at_2s"]
    if label is not None and type(label) is not bool:
        raise ValueError("label is not boolean or null")
    if label is not None and (release is None or release + LABEL_OFFSET > row["last_frame"]):
        raise ValueError("measured label without footage through release +2 seconds")


def plan_membership(rows):
    if not rows:
        raise ValueError("collection manifest is empty")
    for row in rows:
        _validate_row(row)
    for key in ("episode_id", "video_path"):
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError(f"duplicate {key}")
    geometry_by_group = {}
    for row in rows:
        scene = geometry_by_group.setdefault(row["group_id"], row["initial_state_sha256"])
        if scene != row["initial_state_sha256"]:
            raise ValueError(f"inconsistent initial state within {row['group_id']}")
    if len(set(geometry_by_group.values())) != len(geometry_by_group):
        raise ValueError("duplicate initial state in distinct scene groups")
    source_versions = {row["plan_sha256"] for row in rows}
    if len(source_versions) != 1:
        raise ValueError("collection plan versions differ")
    groups = group_splits(geometry_by_group)
    retained = []
    exclusions = Counter()
    for row in sorted(rows, key=lambda row: row["episode_id"]):
        split = groups[row["group_id"]]
        release = row["release_frame"]
        if release is None:
            exclusions[split, "release_unobserved"] += 1
            continue
        if row["upright_supported_at_2s"] is None:
            exclusions[split, "label_unmeasured"] += 1
            continue
        ranges = clip_ranges(release)
        if ranges.min() < row["first_frame"] or ranges.max() > row["last_frame"]:
            exclusions[split, "incomplete_clip_intersection"] += 1
            continue
        retained.append({
            "episode_id": row["episode_id"],
            "group_id": row["group_id"],
            "split": split,
            "release_frame": release,
            "label": row["upright_supported_at_2s"],
            "video_path": row["video_path"],
            "video_sha256": row["video_sha256"],
            "frames_total": row["frames_total"],
            "ranges": ranges.tolist(),
        })
    for split in ("train", "validation", "test"):
        if {row["label"] for row in retained if row["split"] == split} != {True, False}:
            raise ValueError(f"{split} needs both labels after intersection eligibility")
    return {
        "schema_version": 1,
        "configuration": {
            "fps": FPS,
            "clip_frames": FRAMES,
            "lead_frames": LEADS,
            "future_offset_frames": FUTURE_OFFSET,
            "label_offset_frames": LABEL_OFFSET,
            "split_seed": SPLIT_SEED,
            "encoder": MODEL_ID,
            "encoder_revision": MODEL_REVISION,
        },
        "groups": groups,
        "episodes": retained,
        "attempts_total": len(rows),
        "collection_plan_sha256": source_versions.pop(),
        "exclusions": [
            {"split": split, "reason": reason, "count": count}
            for (split, reason), count in sorted(exclusions.items())
        ],
    }


def _load_encoder(batch_size):
    import torch
    from transformers import AutoModel, AutoVideoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required for the frozen encoder")
    model = AutoModel.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=True,
        trust_remote_code=False, attn_implementation="sdpa",
    )
    processor = AutoVideoProcessor.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=True, trust_remote_code=False,
    )
    return FrozenVJEPAEncoder(model, processor, "cuda:0", batch_size, FRAMES)


def cache_role(plan_path, footage, output, role, encoder):
    footage = Path(footage).resolve()
    output = Path(output)
    plan = json.loads(Path(plan_path).read_text())
    selected = [row for row in plan["episodes"] if row["split"] in ROLES[role]]
    if not selected:
        raise ValueError(f"no eligible episodes in role {role}")
    output.mkdir(parents=True, exist_ok=False)
    values, receipts = [], []
    for i, row in enumerate(selected, 1):
        path = (footage / row["video_path"]).resolve()
        if not path.is_relative_to(footage):
            raise ValueError(f"video path escapes footage root: {path}")
        ranges = clip_ranges(row["release_frame"])
        if not np.array_equal(ranges, row["ranges"]):
            raise ValueError(f"clip ranges differ from protocol: {row['episode_id']}")
        bounds = [tuple(pair) for pair in ranges.reshape(-1, 2)]
        video = Video(path, Fraction(FPS), 0, row["video_sha256"], row["frames_total"], SIZE, SIZE)
        clips, digest = _read_clips(video, bounds, FRAMES, intra_only=True)
        features = _embeddings(encoder, clips)
        values.append(features.reshape(2, len(LEADS), -1))
        receipts.append({
            "episode_id": row["episode_id"],
            "video_sha256": digest,
            "clip_sha256": [_decoded_sha256(x) for x in clips],
            "ranges": ranges.tolist(),
        })
        if i == 1 or i % 20 == 0 or i == len(selected):
            print(f"{role} encoded {i}/{len(selected)}", flush=True)
    x = np.stack(values)
    payload = output / "features.npz"
    np.savez_compressed(payload, embeddings=x)
    write_json(output / "cache.json", {
        "role": role,
        "plan_sha256": _sha256(Path(plan_path)),
        "payload_sha256": _sha256(payload),
        "revision": git_revision(),
        "shape": x.shape,
        "receipts": receipts,
        "runtime": package_versions(),
    })


def load_cache(plan_path, cache, role):
    cache = Path(cache)
    manifest = json.loads(Path(plan_path).read_text())
    summary = json.loads((cache / "cache.json").read_text())
    if summary["role"] != role or summary["plan_sha256"] != _sha256(Path(plan_path)):
        raise ValueError("cache role or plan identity mismatch")
    rows = [row for row in manifest["episodes"] if row["split"] in ROLES[role]]
    if len(summary["receipts"]) != len(rows):
        raise ValueError("cache membership length mismatch")
    for row, receipt in zip(rows, summary["receipts"], strict=True):
        if any(receipt[k] != row[k] for k in ("episode_id", "video_sha256", "ranges")):
            raise ValueError("cache episode, video or frame identity mismatch")
    payload = cache / "features.npz"
    if summary["payload_sha256"] != _sha256(payload):
        raise ValueError("cache payload digest mismatch")
    with np.load(payload, allow_pickle=False) as bundle:
        x = bundle["embeddings"]
    if (x.ndim != 4 or list(x.shape) != summary["shape"]
            or x.shape[:3] != (len(rows), 2, len(LEADS)) or x.shape[-1] < 1
            or not np.isfinite(x).all()):
        raise ValueError("cache feature shape or values are invalid")
    return rows, x, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("manifest", type=Path)
    plan.add_argument("output", type=Path)
    cache = commands.add_parser("encode")
    cache.add_argument("plan", type=Path)
    cache.add_argument("footage", type=Path)
    cache.add_argument("output", type=Path)
    cache.add_argument("--role", choices=ROLES, required=True)
    cache.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.command == "plan":
        rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
        result = plan_membership(rows)
        result["collection_manifest_sha256"] = _sha256(args.manifest)
        write_json(args.output, result)
    else:
        import torch

        encoder = _load_encoder(args.batch_size)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            cache_role(args.plan, args.footage, args.output, args.role, encoder)


if __name__ == "__main__":
    main()
