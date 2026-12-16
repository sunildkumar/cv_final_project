"""Derive dense spatial and global FP32 features from a sealed bottle raw cache."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .bottle_raw_loader import (
    POOLING_GRIDS, STRIDE_FRAMES, WIDTH, RawTokenCache, pool_tokens,
)
from .video.bottle_oracle_cache import FRAMES, write_json
from .video.folder_cache import _sha256

SPATIAL_POOLING = "4x4"
SPATIAL_WIDTH = POOLING_GRIDS[SPATIAL_POOLING] ** 2 * WIDTH
SPATIAL_FILE = "spatial_4x4.npy"
GLOBAL_FILE = "global.npy"


def _derive_episode(cache, episode, start, spatial, global_means):
    tokens = cache._array(episode)
    with episode.path.open("rb") as source:
        digest = hashlib.sha256(source.read(tokens.offset))
    for row, clip in enumerate(tokens, start):
        digest.update(memoryview(clip).cast("B"))
        pooled = pool_tokens(clip, SPATIAL_POOLING)
        spatial[row] = pooled
        global_means[row] = pooled.reshape(-1, WIDTH).mean(axis=0, dtype=np.float32)
    if digest.hexdigest() != episode.sha256:
        raise ValueError(f"raw token digest mismatch: {episode.episode_id}")


def _write_features(staging, cache, episodes, count, workers):
    spatial = np.lib.format.open_memmap(
        staging / SPATIAL_FILE, mode="w+", dtype=np.float32, shape=(count, SPATIAL_WIDTH),
    )
    global_means = np.lib.format.open_memmap(
        staging / GLOBAL_FILE, mode="w+", dtype=np.float32, shape=(count, WIDTH),
    )
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = [
            executor.submit(_derive_episode, cache, episode, start, spatial, global_means)
            for episode, start in episodes
        ]
        try:
            for future in as_completed(pending):
                future.result()
        except BaseException:
            executor.shutdown(cancel_futures=True)
            raise
    spatial.flush()
    global_means.flush()


def derive_cache(raw_index, raw_index_sha256, output, *, workers=1):
    """Publish FP32 feature files in raw-index order with half-open row offsets."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    raw_index = Path(raw_index).resolve(strict=True)
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if _sha256(raw_index) != raw_index_sha256:
        raise ValueError("raw index digest mismatch")
    cache = RawTokenCache(raw_index)
    if _sha256(raw_index) != raw_index_sha256:
        raise ValueError("raw index changed during validation")

    spans = []
    rows = []
    count = 0
    for episode in cache.episodes:
        spans.append((episode, count))
        stop = count + len(episode.ends)
        rows.append({
            "episode_id": episode.episode_id,
            "group_id": episode.group_id,
            "split": episode.split,
            "frames_total": episode.frames_total,
            "ends": list(episode.ends),
            "video_sha256": episode.video_sha256,
            "raw_tokens_sha256": episode.sha256,
            "row_start": count,
            "row_stop": stop,
        })
        count = stop

    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
        staging = Path(temporary)
        _write_features(staging, cache, spans, count, workers)
        representations = {
            name: {"path": path, "shape": [count, width], "dtype": "float32",
                   "sha256": _sha256(staging / path)}
            for name, path, width in (
                (SPATIAL_POOLING, SPATIAL_FILE, SPATIAL_WIDTH),
                ("global", GLOBAL_FILE, WIDTH),
            )
        }
        write_json(staging / "index.json", {
            "schema_version": 1,
            "raw_index": str(raw_index),
            "raw_index_sha256": raw_index_sha256,
            "plan_sha256": cache.plan_sha256,
            "frames_per_clip": FRAMES,
            "stride_frames": STRIDE_FRAMES,
            "global_pooling": "FP32 mean of sixteen equal-area FP32 spatial cells",
            "numpy_version": np.__version__,
            "workers": workers,
            "representations": representations,
            "episodes": rows,
        })
        staging.rename(output)
    return output / "index.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-index", type=Path, required=True)
    parser.add_argument("--raw-index-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    index = derive_cache(args.raw_index, args.raw_index_sha256, args.output, workers=args.workers)
    print(f"{_sha256(index)}  {index}")


if __name__ == "__main__":
    main()
