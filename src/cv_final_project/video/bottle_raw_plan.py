"""Inventory the continuous raw-token grid on the frozen Goal 2 development split."""

import argparse
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from .bottle_dynamics_cache import ARRAYS
from .bottle_oracle_cache import FPS, FRAMES, _validate_row, write_json
from .bottle_scale_cache import ORIGINAL_COLLECTION_SHA256, _manifest, plan_chunk
from .encoder import MODEL_ID, MODEL_REVISION
from .folder_cache import _sha256

DEVELOPMENT_INDEX_SHA256 = "9c109c52c064aa16ca05526790c35be3660be8220c091f4cf748db173d53bad2"
STRIDE = 10
TOKEN_DTYPE, TOKEN_SHAPE = ARRAYS["tokens"]
TOKEN_BYTES = TOKEN_DTYPE.itemsize * int(np.prod(TOKEN_SHAPE))


def _inside_file(root, name):
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"expected a file inside {root}: {path}")
    return path


def _sources(index_path, index, original, producer):
    from ..bottle_scale_data import verified_json

    manifest = original / "manifest.jsonl"
    if _sha256(manifest) != ORIGINAL_COLLECTION_SHA256:
        raise ValueError("original collection differs from the frozen release")
    yield original, _manifest(manifest)

    for part in index["parts"][1:]:
        cache = (index_path.parent / part["path"]).resolve()
        worker, chunk = cache.parent.name, cache.name
        if not re.fullmatch(r"worker-\d+", worker) or not re.fullmatch(r"part-\d+", chunk):
            raise ValueError(f"unexpected development cache part path: {cache}")
        root = (producer / "train" / worker / chunk).resolve(strict=True)
        if not root.is_relative_to(producer / "train"):
            raise ValueError(f"producer path escapes the training root: {root}")
        if plan_chunk(root, "development") != verified_json(cache / "plan.json", part["plan_sha256"]):
            raise ValueError(f"producer differs from the indexed development plan: {root}")
        yield root, _manifest(root / "manifest.jsonl")


def _inventory_row(episode, source, footage):
    old = episode.row
    episode_id = source["episode_id"]
    if any(old[key] != source[key] for key in (
        "episode_id", "group_id", "video_path", "video_sha256", "frames_total",
    )) or old["decoded_video_sha256"] != source["video_sha256"]:
        raise ValueError(f"footage and cached episode differ: {episode_id}")
    video_path = _inside_file(footage, source["video_path"])
    if video_path.stat().st_size == 0:
        raise ValueError(f"empty source video: {video_path}")

    ends = list(range(FRAMES - 1, source["frames_total"], STRIDE))
    source_rows = {end: i for i, end in enumerate(old["current_ends"])}
    reuse = {str(end): source_rows[end] for end in ends if end in source_rows}
    tokens_path = _inside_file(episode.directory, old["tokens"])
    tokens_sha256 = old["sha256"]["tokens"]
    if tokens_path.parent != episode.directory or not re.fullmatch(r"[a-f0-9]{64}", tokens_sha256):
        raise ValueError(f"invalid source token receipt: {tokens_path}")
    # Check the array metadata without reading token payloads. Extraction rehashes
    # the referenced payload before copying any reused rows.
    tokens = np.load(tokens_path, mmap_mode="r", allow_pickle=False)
    if (tokens.dtype != TOKEN_DTYPE or tokens.shape != (len(source_rows), *TOKEN_SHAPE)
            or tokens_path.stat().st_size != tokens.offset + tokens.nbytes):
        raise ValueError(f"invalid source token array: {tokens_path}")
    return {
        "episode_id": episode_id, "group_id": source["group_id"], "split": old["split"],
        "video_path": str(video_path), "video_sha256": source["video_sha256"],
        "frames_total": source["frames_total"], "ends": ends, "reuse": reuse,
        "tokens_path": str(tokens_path), "tokens_sha256": tokens_sha256,
    }


def build_plan(index_path, sha256, original, producer):
    """Bind footage and reusable rows to the one released 700-scene train index."""
    from ..bottle_scale_data import NEW_TRAIN, load_index, verified_json

    if sha256 != DEVELOPMENT_INDEX_SHA256:
        raise ValueError("raw inventory requires the released expanded development index SHA-256")
    index_path = Path(index_path).resolve(strict=True)
    index = verified_json(index_path, sha256)
    cache = load_index(index_path, "development", sha256)
    if (cache.identity["encoder"], cache.identity["encoder_revision"]) != (MODEL_ID, MODEL_REVISION):
        raise ValueError("development index encoder differs from the raw extraction pin")
    if "data_overlay_sha256" in cache.identity:
        raise ValueError("raw inventory requires source paths from the production cache")
    if {split: len(ids) for split, ids in cache.scene_ids.items()} != {"train": 700, "validation": 30}:
        raise ValueError("raw inventory requires 700 training and 30 validation scenes")

    groups = {group: split for split, ids in cache.scene_ids.items() for group in ids}
    expected = {f"{group}-attempt-{i}": (group, split)
                for group, split in groups.items() for i in range(5)}
    indexed = {episode.row["episode_id"]: episode for episode in cache.episodes}
    if indexed.keys() != expected.keys() or len(indexed) != len(cache.episodes):
        raise ValueError("indexed development episodes differ from the exact five-attempt register")

    original, producer = (Path(path).resolve(strict=True) for path in (original, producer))
    episodes = {}
    videos, payloads = set(), set()
    for footage, rows in _sources(index_path, index, original, producer):
        for row in rows:
            group = row["group_id"]
            if footage == original and group not in groups:
                continue
            _validate_row(row)
            episode_id = row["episode_id"]
            if (episode_id in episodes or episode_id not in expected
                    or (group, indexed[episode_id].row["split"]) != expected[episode_id]
                    or (footage == original) == (group in NEW_TRAIN)):
                raise ValueError(f"duplicate or unexpected producer episode: {episode_id}")
            result = _inventory_row(indexed[episode_id], row, footage)
            if result["video_path"] in videos or result["tokens_path"] in payloads:
                raise ValueError(f"duplicate video or token path: {episode_id}")
            videos.add(result["video_path"])
            payloads.add(result["tokens_path"])
            episodes[episode_id] = result
    if episodes.keys() != expected.keys():
        raise ValueError(f"missing development episodes: {sorted(expected.keys() - episodes.keys())[:10]}")

    ordered = [episodes[episode] for episode in sorted(episodes)]
    counts = {split: {"episodes": 0, "clips": 0, "reused_clips": 0, "new_clips": 0}
              for split in ("train", "validation")}
    for row in ordered:
        split = counts[row["split"]]
        clips, reused = len(row["ends"]), len(row["reuse"])
        split["episodes"] += 1
        split["clips"] += clips
        split["reused_clips"] += reused
        split["new_clips"] += clips - reused
    totals = {key: counts["train"][key] + counts["validation"][key] for key in counts["train"]}
    return {
        "schema_version": 1, "role": "development", "index_sha256": sha256,
        "encoder": MODEL_ID, "encoder_revision": MODEL_REVISION,
        "fps": FPS, "frames_per_clip": FRAMES, "stride_frames": STRIDE,
        "token_shape": list(TOKEN_SHAPE), "token_dtype": TOKEN_DTYPE.name,
        "counts": {**counts, "total": totals},
        "bytes": {"token_payload": totals["clips"] * TOKEN_BYTES,
                  "reused_payload": totals["reused_clips"] * TOKEN_BYTES,
                  "new_payload": totals["new_clips"] * TOKEN_BYTES},
        "episodes": ordered,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--producer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = build_plan(args.index, args.sha256, args.original, args.producer)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        path = Path(temporary) / "plan.json"
        write_json(path, plan)
        args.output.hardlink_to(path)
    print(json.dumps({"counts": plan["counts"], "bytes": plan["bytes"]}, sort_keys=True))


if __name__ == "__main__":
    main()
