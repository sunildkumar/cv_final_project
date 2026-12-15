"""Warm the shared Linux page cache or stage exact compact means before a run."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from .task3_data import inventory
from .task3_monitor import monitor_rows
from .video.collection import digest


def stage(rows, manifest, output=None):
    means = {}
    size = 0
    started = time.monotonic()
    for i, row in enumerate(rows):
        path = row["path"]
        if digest(path) != row["sha256"]:
            raise ValueError(f"token checksum mismatch for {path}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if (array.shape != (row["frames"] // 16, 2048, 1024) or array.dtype != np.float16
                or row["grid"] != [8, 16, 16] or row["order"] != "time,row,column"):
            raise ValueError(f"unexpected token geometry for {path}")
        if output:
            means[row["episode_id"]] = array.mean(axis=1, dtype=np.float32)
        size += path.stat().st_size
        if (i + 1) % 50 == 0:
            print(i + 1, "episodes checked", flush=True)
    result = dict(manifest_sha256=digest(manifest), episodes=len(rows), bytes=size,
                  seconds=time.monotonic() - started)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            np.savez(stream, **means)
        result["sha256"] = digest(output)
        output.with_suffix(".json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


def load_means(path, manifest):
    info = json.loads(path.with_suffix(".json").read_text())
    if info["manifest_sha256"] != digest(manifest) or info["sha256"] != digest(path):
        raise ValueError("staged pooled cache changed")
    with np.load(path, allow_pickle=False) as arrays:
        return {name: arrays[name] for name in arrays.files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="Optional compact means NPZ")
    parser.add_argument("--test", action="store_true", help="Only after held-out release")
    args = parser.parse_args()
    rows = monitor_rows(inventory(args.manifest), args.labels)
    stage([r for r in rows if (r["split"] == "test") == args.test], args.manifest, args.output)


if __name__ == "__main__":
    main()
