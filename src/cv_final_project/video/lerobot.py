"""Read LeRobot v3 metadata directly; simulator/policy packages are not required."""

import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
import numpy as np
import pyarrow.parquet as pq

from .data import Episode, write_manifest

DATASET_ID = "lerobot/libero_10"
DATASET_REVISION = "551d7d86f25edd0ffeda8b60053c15438cfd1d6a"
DEFAULT_CAMERA = "observation.images.image"


def _path(root, relative):
    root = Path(root).resolve()
    result = (root / relative).resolve()
    if not result.is_relative_to(root):
        raise ValueError("dataset path escapes its root")
    return result


def _metadata(root):
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text())
    if info.get("codebase_version") != "v3.0":
        raise ValueError("only LeRobot v3.0 is supported; convert older datasets explicitly")
    paths = sorted(root.glob("meta/episodes/chunk-*/*.parquet"))
    if not paths:
        raise ValueError("missing LeRobot v3 episode metadata")
    rows = [row for path in paths for row in pq.read_table(path).to_pylist()]
    by_id = {int(row["episode_index"]): row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate LeRobot episode metadata")
    return info, by_id


def _files(info, row, camera):
    prefix = f"videos/{camera}"
    return (
        info["data_path"].format(chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]),
        info["video_path"].format(video_key=camera, chunk_index=row[f"{prefix}/chunk_index"],
                                  file_index=row[f"{prefix}/file_index"]),
    )


def import_lerobot(root, output, episode_ids, camera=DEFAULT_CAMERA, split="train",
                   repo_id="local", revision=None):
    """Create a portable manifest, preserving video offsets and actual row timestamps."""
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if not episode_ids or len(set(episode_ids)) != len(episode_ids):
        raise ValueError("choose distinct episode IDs explicitly")
    info, rows = _metadata(root)
    if info["features"].get(camera, {}).get("dtype") != "video":
        raise ValueError(f"camera {camera!r} is not a video feature")
    missing = set(episode_ids) - rows.keys()
    if missing:
        raise ValueError(f"episode IDs missing from metadata: {sorted(missing)}")
    tasks = {}
    for row in pq.read_table(root / "meta/tasks.parquet").to_pylist():
        # v3 tasks often use a pandas string index, not a literal 'task' column.
        text = row.get("task", row.get("__index_level_0__"))
        if not isinstance(text, str) or not text:
            raise ValueError("tasks.parquet needs task or __index_level_0__ strings")
        tasks[int(row["task_index"])] = text
    episodes, file_cache = [], {}
    for episode_id in episode_ids:
        row = rows[episode_id]
        data_name, video_name = _files(info, row, camera)
        path = _path(root, data_name)
        if data_name not in file_cache:
            schema = pq.read_schema(path).names
            required = ["episode_index", "frame_index", "timestamp", "task_index"]
            if not set(required).issubset(schema):
                raise ValueError("frame table is missing episode/frame/timestamp/task columns")
            file_cache[data_name] = pq.read_table(path, columns=required).to_pylist()
        frames = sorted((f for f in file_cache[data_name] if f["episode_index"] == episode_id),
                        key=lambda f: f["frame_index"])
        count = int(row["length"])
        if len(frames) != count or [f["frame_index"] for f in frames] != list(range(count)):
            raise ValueError("episode frame table is incomplete or frame indices are not contiguous")
        task_indices = {int(f["task_index"]) for f in frames}
        if len(task_indices) != 1 or not task_indices.issubset(tasks):
            raise ValueError("episode must have one known task")
        offset = float(row[f"videos/{camera}/from_timestamp"])
        end = float(row[f"videos/{camera}/to_timestamp"])
        if not np.isclose(end - offset, count / info["fps"], atol=1e-3, rtol=0):
            raise ValueError("video episode span does not match frame count/fps")
        video = _path(root, video_name)
        if not video.is_file():
            raise FileNotFoundError(video)
        episodes.append(Episode(
            episode_id=f"{repo_id}@{revision or 'local'}/{episode_id}", split=split,
            task=tasks[next(iter(task_indices))], camera=camera,
            video_path=os.path.relpath(video, output.parent),
            timestamps=tuple(float(f["timestamp"]) for f in frames), fps=float(info["fps"]),
            video_offset_seconds=offset,
        ))
    source = {
        "kind": "lerobot-v3", "repo_id": repo_id, "revision": revision,
        "info_sha256": hashlib.sha256((root / "meta/info.json").read_bytes()).hexdigest(),
        "episode_ids": list(episode_ids), "camera": camera,
        "labels": "no intermediate event labels inferred; state/actions remain in original LeRobot files",
    }
    write_manifest(output, episodes, source)
    return episodes


def fetch_lerobot(root, output, episode_ids, camera=DEFAULT_CAMERA, split="train",
                  repo_id=DATASET_ID, revision=DATASET_REVISION, max_download_mb=1024):
    """Download metadata and selected episodes' required files, then import.

    Videos can contain many episodes; selecting one does not imply downloading
    only that episode. A total advertised-size limit covers every requested file.
    """
    if Path(output).exists():
        raise FileExistsError(output)
    if not episode_ids or len(set(episode_ids)) != len(episode_ids):
        raise ValueError("choose distinct episode IDs")
    if not np.isfinite(max_download_mb) or max_download_mb <= 0:
        raise ValueError("download limit must be positive")
    api = HfApi().dataset_info(repo_id, revision=revision, files_metadata=True)
    sha = api.sha
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "source-revision.json"
    identity = {"repo_id": repo_id, "revision": sha}
    if marker.exists() and json.loads(marker.read_text()) != identity:
        raise ValueError("download directory belongs to another dataset/revision; choose a new root")
    if not marker.exists() and any(root.iterdir()):
        raise ValueError("nonempty download root has no provenance marker; use a fresh root or import local data")
    marker.write_text(json.dumps(identity, indent=2) + "\n")
    sizes = {s.rfilename: s.size for s in api.siblings}
    requested, total = set(), 0

    def download(relative):
        nonlocal total
        if relative in requested:
            return
        size = sizes.get(relative)
        if size is None:
            raise ValueError(f"cannot budget missing/unknown-size upstream file: {relative}")
        total += size
        if total > max_download_mb * 1024**2:
            raise ValueError("required shared files exceed download budget; raise --max-download-mb deliberately")
        requested.add(relative)
        hf_hub_download(repo_id, relative, repo_type="dataset", revision=sha, local_dir=root)

    for relative in sorted(sizes):
        if relative in ("meta/info.json", "meta/tasks.parquet") or relative.startswith("meta/episodes/"):
            download(relative)
    info, rows = _metadata(root)
    if camera not in info["features"]:
        raise ValueError("unknown camera")
    for episode_id in episode_ids:
        if episode_id not in rows:
            raise ValueError(f"unknown episode ID: {episode_id}")
        for relative in _files(info, rows[episode_id], camera):
            download(relative)
    return import_lerobot(root, output, episode_ids, camera, split, repo_id, sha)
