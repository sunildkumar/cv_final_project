"""Produce paired compact and full token caches only for fresh training scenes."""

import argparse
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from .task3_cache import extract, inventory, load_encoder
from .task3_tokens import GRID, compare, digest, require
from .task3_token_audit import publish


def save(video, row, output, encoder):
    require(digest(video) == row["video_sha256"], video)
    compact = output / row["path"]
    tokens = compact.with_suffix(".npy")
    record = compact.with_suffix(".json")
    if record.exists():
        verify(row, output)
        return
    means = []

    def encode(clips):
        # Run the legacy GPU reduction before casting stored tokens.
        full = encoder.encode(clips, tokens=True)
        import torch

        means.append(torch.from_numpy(full).cuda().mean(1).cpu().numpy())
        return full.astype(np.float16)

    raw = extract(video, row["frames"], 20, encode, 4)
    pooled = np.concatenate(means)
    error = compare(raw, pooled)
    compact.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=compact.parent) as tmp:
        a, b, c = (Path(tmp) / p.name for p in (compact, tokens, record))
        np.savez(a, embeddings=pooled)
        np.save(b, raw, allow_pickle=False)
        c.write_text(
            json.dumps(
                dict(
                    compact=digest(a),
                    tokens=digest(b),
                    error=error,
                    receipt=row["receipt_sha256"],
                )
            )
        )
        for src, dest in ((a, compact), (b, tokens), (c, record)):
            src.replace(dest)


def verify(row, output):
    compact = output / row["path"]
    tokens = compact.with_suffix(".npy")
    with np.load(compact) as data:
        pooled = data["embeddings"]
    raw = np.load(tokens, mmap_mode="r", allow_pickle=False)
    require(
        pooled.shape == (row["frames"] // 16, 1024) and pooled.dtype == np.float32,
        compact,
    )
    error = compare(raw, pooled)
    hashes = dict(
        compact=digest(compact),
        tokens=digest(tokens),
        error=error,
        receipt=row["receipt_sha256"],
    )
    require(json.loads(compact.with_suffix(".json").read_text()) == hashes, compact)
    return (
        dict(row, path=str(compact.resolve()), sha256=hashes["compact"]),
        dict(
            row,
            path=str(tokens.resolve()),
            sha256=hashes["tokens"],
            pooled_sha256=hashes["compact"],
            pooling="none",
            grid=list(GRID),
            order="time,row,column",
            dtype="float16",
            shape=list(raw.shape),
            max_relative_l2=error,
        ),
    )


def collect(a):
    encoder = load_encoder("vjepa", "cuda", 4).__self__
    todo = {
        a.root / f"production/scene-{i:04d}/attempt-{j}/receipt.json"
        for i in range(200, 200 + a.extra)
        if i >= 200 + a.skip_verified and i % a.shards == a.shard
        for j in range(5)
    }
    while todo:
        ready = {p for p in todo if p.exists()}
        for video, row in inventory(ready, "vjepa"):
            require(row["split"] == "train", video)
            save(video, row, a.root / "cache", encoder)
            todo.remove(video.parent / "receipt.json")
            print(row["episode_id"], len(todo), "remaining", flush=True)
        if todo:
            time.sleep(15)


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def merge(a):
    from .video.diversity_audit import audit

    source = a.root / "production"
    audit(source, prior=a.prior, extra=a.extra)
    out = a.root / f"merged-{a.extra}"
    out.mkdir(exist_ok=True)
    paths = [
        source / f"scene-{i:04d}/attempt-{j}/receipt.json"
        for i in range(200, 200 + a.extra)
        for j in range(5)
    ]
    rows = [r for _, r in inventory(paths, "vjepa")]
    extra = [verify(r, a.root / "cache") for r in rows]
    combined = {}
    for index, (name, path) in enumerate(
        (("pooled", a.base_pooled), ("tokens", a.base_tokens))
    ):
        base = [
            dict(r, path=str((path.parent / r["path"]).absolute())) for r in read(path)
        ]
        require(len(base) == 1000, path)
        for key in ("episode_id", "scene_id", "scene_sha256", "video_sha256"):
            require(not {r[key] for r in base}.intersection(r[key] for r in rows), key)
        combined[name] = base + [pair[index] for pair in extra]
    labels = read(a.root / f"annotations/labels-{a.extra}.jsonl")
    expected = {
        r["episode_id"]: r["video_sha256"]
        for r in rows
        if r["first_success_frame"] is None
    }
    require(
        len(labels) == len(expected)
        and all(r["split"] == "train" for r in labels)
        and {r["episode_id"]: r["video_sha256"] for r in labels} == expected,
        "timeout coverage",
    )
    combined["labels"] = read(a.base_labels) + labels
    if a.extra == 140:
        for name, merged in combined.items():
            prior = read(a.root / "merged-50" / f"{name}.jsonl")
            require(merged[: len(prior)] == prior, f"changed +50 prefix in {name}")
    for name, merged in combined.items():
        publish(out / f"{name}.jsonl", merged)
    print(
        "new episodes",
        len(rows),
        "timeouts",
        len(labels),
        "resolved",
        sum(r["onset"] is not None for r in labels),
    )
    print("new clips", sum(r["frames"] // 16 for r in rows))
    for path in sorted(out.glob("*.jsonl")):
        print(path, digest(path))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--extra", type=int, choices=(50, 140), required=True)
    sub = p.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("collect")
    c.add_argument(
        "--skip-verified",
        type=int,
        choices=(0, 50),
        default=0,
        help="Skip the already audited first 50 scenes during encoding. Merge still verifies them.",
    )
    c.add_argument("--shard", type=int, default=0)
    c.add_argument("--shards", type=int, default=1)
    m = sub.add_parser("merge")
    for key in ("base-pooled", "base-tokens", "base-labels"):
        m.add_argument("--" + key, type=Path, required=True)
    m.add_argument("--prior", type=Path, nargs="+", required=True)
    a = p.parse_args()
    if a.mode == "collect":
        require(0 <= a.shard < a.shards, "shard")
        if a.skip_verified:
            require(
                a.extra == 140 and (a.root / "merged-50" / "labels.jsonl").is_file(),
                "missing +50 release",
            )
        collect(a)
    else:
        merge(a)


if __name__ == "__main__":
    main()
