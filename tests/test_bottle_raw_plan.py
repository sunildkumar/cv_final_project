from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
pytest.importorskip("torch")

from cv_final_project.video import bottle_raw_plan as raw


@pytest.fixture
def episode(tmp_path, monkeypatch):
    monkeypatch.setattr(raw, "TOKEN_SHAPE", (2, 3))
    source = {
        "episode_id": "scene-attempt-0", "group_id": "scene",
        "video_path": "full.mp4", "video_sha256": "a" * 64, "frames_total": 76,
    }
    (tmp_path / "full.mp4").write_bytes(b"fixture source")
    cached = {
        **source, "split": "validation", "decoded_video_sha256": "a" * 64,
        "tokens": "tokens.npy", "current_ends": [15, 23, 35],
        "sha256": {"tokens": "b" * 64},
    }
    np.save(tmp_path / cached["tokens"], np.zeros((3, 2, 3), dtype=np.float16))
    return SimpleNamespace(row=cached, directory=tmp_path), source


def test_continuous_grid_reuses_exact_current_rows_and_keeps_last_endpoint(episode):
    cached, source = episode
    row = raw._inventory_row(cached, source, cached.directory)
    assert row["ends"] == [15, 25, 35, 45, 55, 65, 75]
    assert row["reuse"] == {"15": 0, "35": 2}
    assert row["tokens_sha256"] == "b" * 64
    assert row["video_sha256"] == "a" * 64
    assert Path(row["video_path"]) == cached.directory / "full.mp4"
    assert Path(row["tokens_path"]) == cached.directory / "tokens.npy"


def test_raw_inventory_rejects_changed_decoded_video_and_array_metadata(episode):
    cached, source = episode
    with pytest.raises(ValueError, match="footage and cached episode differ"):
        raw._inventory_row(cached, {**source, "video_sha256": "c" * 64}, cached.directory)
    np.save(cached.directory / "tokens.npy", np.zeros((2, 2, 3), dtype=np.float16))
    with pytest.raises(ValueError, match="invalid source token array"):
        raw._inventory_row(cached, source, cached.directory)


def test_raw_inventory_rejects_an_unreviewed_index_digest(tmp_path):
    with pytest.raises(ValueError, match="released expanded development index"):
        raw.build_plan(tmp_path / "index.json", "0" * 64, tmp_path, tmp_path)
