"""Stage added training episodes on local disk without rereading the base token archive."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from .raw_stage import load_means
from .raw_tokens import release_pages
from .raw_train import check_extension
from .task3_data import inventory
from .task3_monitor import monitor_rows
from .video.collection import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "labels", "base-manifest", "base-labels", "base-pooled", "output", "local-extra"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--local-limit-gib", type=float)
    parser.add_argument("--prefix-manifest", type=Path)
    parser.add_argument("--prefix-labels", type=Path)
    args = parser.parse_args()
    source = inventory(args.manifest)
    check_extension(source, args.labels, args.base_manifest, args.base_labels)
    if bool(args.prefix_manifest) != bool(args.prefix_labels):
        parser.error("supply both prefix inputs")
    if args.prefix_manifest:
        check_extension(source, args.labels, args.prefix_manifest, args.prefix_labels)
    rows = monitor_rows(source, args.labels)
    means = load_means(args.base_pooled, args.base_manifest)
    args.local_extra.mkdir(parents=True, exist_ok=True)
    used = sum(p.stat().st_size for p in args.local_extra.glob("*.npy"))
    limit = float("inf") if args.local_limit_gib is None else args.local_limit_gib * 2**30
    local, shared = 0, 0
    for r in rows:
        if r["scene_id"] < 200:
            continue
        path = args.local_extra / (r["sha256"] + ".npy")
        if not path.exists() and used + r["path"].stat().st_size > limit:
            path = r["path"]
        if not path.exists():
            temp = path.with_suffix(".partial")
            shutil.copyfile(r["path"], temp)
            release_pages(r["path"])
            if digest(temp) != r["sha256"]:
                raise ValueError(f"copy failed integrity check {temp}")
            temp.replace(path)
            used += path.stat().st_size
        elif digest(path) != r["sha256"]:
            raise ValueError(f"staged hash mismatch {path}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.shape != (r["frames"] // 16, 2048, 1024) or array.dtype != np.float16:
            raise ValueError(f"invalid extension geometry {path}")
        means[r["episode_id"]] = array.mean(axis=1, dtype=np.float32)
        del array
        if path == r["path"]:
            shared += 1
        else:
            local += 1
            release_pages(path)
        if (local + shared) % 50 == 0:
            print(local, "local and", shared, "shared extensions checked", flush=True)
    if set(means) != {r["episode_id"] for r in rows if r["split"] != "test"}:
        raise ValueError("unexpected pooled stage membership")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez(stream, **means)
    info = dict(episodes=len(means), local=local, shared=shared, local_bytes=used, sha256=digest(args.output), manifest_sha256=digest(args.manifest))
    args.output.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    main()
