"""Stage a byte-identical subset of development features on local storage."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket

from .video.bottle_oracle_cache import _sha256, write_json

ARRAYS = ("tokens", "current", "future")
COPY_WORKERS = 4
GIB = 2**30


def _array_path(directory, filename):
    path = (directory / filename).resolve()
    if Path(filename).name != filename or path.parent != directory:
        raise ValueError(f"feature filename escapes its episode directory: {filename}")
    return path


def _copy_episode(episode, root):
    row = episode.row
    local = root / row["episode_id"]
    local.mkdir(mode=0o700)
    sha, sizes = {}, {}
    for name in ARRAYS:
        source = _array_path(episode.directory, row[name])
        destination = local / source.name
        digest = hashlib.sha256()
        with source.open("rb") as src, destination.open("xb") as dst:
            while chunk := src.read(8 * 1024 * 1024):
                digest.update(chunk)
                dst.write(chunk)
        sha[name] = digest.hexdigest()
        sizes[name] = destination.stat().st_size
        if sha[name] != row["sha256"][name]:
            raise ValueError(f"staged payload differs from released source digest: {source}")
        destination.chmod(0o400)
    return {"episode_id": row["episode_id"], "sha256": sha, "bytes": sizes}


def stage(cache, root, byte_budget):
    if cache.identity["role"] != "development":
        raise ValueError("only development features can be staged")
    root = root.resolve()
    reserve = 8 * GIB
    if root.exists() or byte_budget < 1 or byte_budget + reserve > shutil.disk_usage(root.parent).free:
        raise ValueError("new staging directory requires the requested capacity plus 8 GiB free")
    selected, copied_bytes = [], 0
    for ep in sorted(cache.episodes, key=lambda ep: (ep.row["split"] != "validation", ep.row["episode_id"])):
        episode_id = ep.row["episode_id"]
        if Path(episode_id).name != episode_id:
            raise ValueError(f"invalid episode ID: {episode_id}")
        byte_count = sum(_array_path(ep.directory, ep.row[name]).stat().st_size for name in ARRAYS)
        if copied_bytes + byte_count > byte_budget:
            continue
        selected.append(ep)
        copied_bytes += byte_count
    if not selected:
        raise ValueError("staging budget cannot fit an episode")
    root.mkdir(mode=0o700)
    with ThreadPoolExecutor(max_workers=COPY_WORKERS) as threads:
        entries = list(threads.map(lambda ep: _copy_episode(ep, root), selected))
    manifest = root / "overlay.json"
    write_json(manifest, {
        "host": socket.gethostname(), "index_sha256": cache.identity["index_sha256"],
        "bytes": copied_bytes, "episodes": entries,
    })
    manifest.chmod(0o400)
    return manifest, copied_bytes, len(entries)


def apply_overlay(episodes, index_digest, path, digest):
    path = Path(path).resolve()
    if _sha256(path) != digest:
        raise ValueError("staging manifest digest differs from the supplied SHA-256")
    report = json.loads(path.read_text())
    if report["host"] != socket.gethostname() or report["index_sha256"] != index_digest:
        raise ValueError("staging manifest applies to a different host or development index")
    requested = {row["episode_id"]: row for row in report["episodes"]}
    native = {ep.row["episode_id"]: ep for ep in episodes}
    if (not requested or len(requested) != len(report["episodes"])
            or not requested.keys() <= native.keys()):
        raise ValueError("staging manifest includes invalid or repeated episode identities")
    root = path.parent

    def verify(episode_id):
        ep, row = native[episode_id], requested[episode_id]
        directory = (root / episode_id).resolve()
        if directory.parent != root or Path(episode_id).name != episode_id:
            raise ValueError("invalid staged episode directory")
        for name in ARRAYS:
            array = _array_path(directory, ep.row[name])
            if (row["sha256"][name] != ep.row["sha256"][name]
                    or array.stat().st_size != row["bytes"][name]
                    or _sha256(array) != ep.row["sha256"][name]):
                raise ValueError(f"staged array does not match released bytes: {array}")
        return episode_id, directory

    with ThreadPoolExecutor(max_workers=COPY_WORKERS) as threads:
        local = dict(threads.map(verify, requested))
    if sum(sum(row["bytes"].values()) for row in requested.values()) != report["bytes"]:
        raise ValueError("staging manifest byte count differs")
    return [replace(ep, overlay_directory=local[ep.row["episode_id"]])
            if ep.row["episode_id"] in local else ep for ep in episodes]


def main():
    from .bottle_scale_data import load_index

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("index_sha256")
    parser.add_argument("output", type=Path)
    parser.add_argument("--gib", type=float, default=50)
    args = parser.parse_args()
    if os.environ.get("BOTTLE_SCALE_OVERLAY") or os.environ.get("BOTTLE_SCALE_OVERLAY_SHA256"):
        parser.error("stage from the native source with overlay environment variables unset")
    cache = load_index(args.index, "development", args.index_sha256)
    path, copied, count = stage(cache, args.output, int(args.gib * GIB))
    print(json.dumps({"path": str(path), "sha256": _sha256(path), "bytes": copied, "episodes": count}))


if __name__ == "__main__":
    main()
