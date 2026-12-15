from types import SimpleNamespace

import numpy as np
import pytest

from cv_final_project import task3_tokens as cache


def test_mmap_roundtrip_and_corruption(tmp_path, monkeypatch):
    source = tmp_path/"scene-0000/attempt-0"
    source.mkdir(parents=True)
    (source/"episode.mp4").write_bytes(b"fixture")
    (source/"receipt.json").write_text("{}")
    features = np.arange(2048, dtype=np.float16)[None, :, None].repeat(1024, axis=2)
    monkeypatch.setattr(cache, "extract", lambda *args: features)
    pooled = source.with_suffix(".npz")
    np.savez(pooled, embeddings=features.mean(axis=1, dtype=np.float32))
    row = dict(path="scene-0000/attempt-0.npz", scene_id=0, episode_id="fixture/scene-0000/attempt-0",
               frames=19, receipt_sha256=cache.digest(source/"receipt.json"),
               video_sha256=cache.digest(source/"episode.mp4"), sha256=cache.digest(pooled))
    args = SimpleNamespace(production=tmp_path, pooled=tmp_path/"manifest", output=tmp_path/"output")
    record = cache.episode(row, args, object())
    assert cache.episode(row, args, None) == record
    tokens = np.load(args.output/record["path"], mmap_mode="r+")
    grid = tokens.reshape(1, *record["grid"], 1024)
    assert grid[0, 2, 3, 4, 0] == 2*256 + 3*16 + 4
    grid[0, 2, 3, 4, 0] += 1
    tokens.flush()
    with pytest.raises(ValueError):
        cache.episode(row, args, None)


def test_wrong_pool_or_geometry():
    features = np.ones((1, 2048, 1024), dtype=np.float16)
    with pytest.raises(ValueError):
        cache.compare(features, np.zeros((1, 1024)))
    with pytest.raises(ValueError):
        cache.compare(features[:, :-1], np.ones((1, 1024)))
