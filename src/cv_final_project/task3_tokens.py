"""Preserve unpooled V-JEPA 2 tokens in memory-mappable per-episode arrays."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from .task3_cache import extract
from .video.encoder import FrozenVJEPAEncoder, MODEL_ID, MODEL_REVISION

GRID = (8, 16, 16)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, context):
    if not ok:
        raise ValueError(context)


def compare(tokens, pooled):
    require(tokens.shape == (len(pooled), 2048, 1024) and tokens.dtype == np.float16, tokens.shape)
    means = tokens.mean(axis=1, dtype=np.float32)
    relative = np.linalg.norm(means-pooled, axis=1)/np.maximum(np.linalg.norm(pooled, axis=1), 1e-12)
    require(np.isfinite(means).all() and relative.max() < .001, relative)
    return float(relative.max())


def episode(row, args, encode):
    rel = Path(row["path"])
    require(rel.parts == (f"scene-{row['scene_id']:04d}", row["episode_id"].split("/")[-1]+".npz"), rel)
    source = args.production / rel.with_suffix("")
    video = source/"episode.mp4"
    reference = args.pooled.parent/rel
    require(digest(source/"receipt.json") == row["receipt_sha256"]
            and digest(video) == row["video_sha256"] and digest(reference) == row["sha256"], source)
    with np.load(reference) as data:
        pooled = data["embeddings"]
    require(pooled.shape == (row["frames"]//16, 1024), source)
    target = args.output/rel.with_suffix(".npy")
    sidecar = target.with_suffix(".json")
    if not sidecar.exists():
        require(encode is not None, target)
        tokens = extract(video, row["frames"], 20, encode, 4)
        error = compare(tokens, pooled)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            path = Path(tmp)/"tokens.npy"
            np.save(path, tokens, allow_pickle=False)
            record = dict(row, path=target.relative_to(args.output).as_posix(),
                          pooled_sha256=row["sha256"], sha256=digest(path), pooling="none",
                          grid=list(GRID), order="time,row,column", dtype="float16",
                          shape=list(tokens.shape), max_relative_l2=error)
            meta = Path(tmp)/"record.json"
            meta.write_text(json.dumps(record, sort_keys=True))
            path.replace(target)
            meta.replace(sidecar)
        return record
    record = json.loads(sidecar.read_text())
    tokens = np.load(target, mmap_mode="r", allow_pickle=False)
    require(record == dict(row, path=target.relative_to(args.output).as_posix(),
                           pooled_sha256=row["sha256"], sha256=digest(target), pooling="none",
                           grid=list(GRID), order="time,row,column", dtype="float16",
                           shape=list(tokens.shape), max_relative_l2=compare(tokens, pooled)), target)
    return record


def inventory(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    require(len(rows) == len({r["episode_id"] for r in rows}) == 1000, "episodes")
    require(Counter(r["scene_id"] for r in rows) == Counter({i:5 for i in range(200)}), "scenes")
    scenes = {}
    for r in rows:
        scene = r["scene_id"]
        split = "train" if scene < 140 else "val" if scene < 170 else "test"
        require(r["episode_id"] in {f"task3-moderate/scene-{scene:04d}/attempt-{i}" for i in range(5)}, r)
        require(scenes.setdefault(scene, r["scene_sha256"]) == r["scene_sha256"], r)
        require(r["split"] == split and r["revision"] == MODEL_REVISION and r["model_id"] == MODEL_ID
                and r["fps"] == 20 and r["clip_frames"] == r["stride"] == 16, r)
    require(len(set(scenes.values())) == 200, "repeated scene")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("production", "pooled", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--qualify", action="store_true")
    a = p.parse_args()
    require(0 <= a.shard < a.shards and not (a.qualify and a.shard), "mode")
    rows = inventory(a.pooled)
    a.output.mkdir(parents=True, exist_ok=True)
    from transformers import AutoModel, AutoVideoProcessor

    encoder = FrozenVJEPAEncoder(
        AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION),
        AutoVideoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION),
        "cuda", 4, 16,
    )
    config = encoder.model.config
    print("geometry", config.tubelet_size, config.patch_size, config.crop_size, flush=True)
    require((config.tubelet_size, config.patch_size, config.crop_size) == (2,16,256), "geometry")

    def encode(clips):
        raw = encoder.encode(clips, tokens=True)
        if a.qualify:
            print("output", raw.shape, raw.dtype, flush=True)
        return raw.astype(np.float16)

    count = 0
    for r in rows[:1] if a.qualify else rows:
        if r["scene_id"] % a.shards != a.shard:
            continue
        record = episode(r, a, encode)
        count += 1
        print(count, record["path"], record["shape"], record["max_relative_l2"], flush=True)


if __name__ == "__main__":
    main()
