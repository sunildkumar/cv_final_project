import hashlib
import json

import numpy as np
import pytest

from cv_final_project.bottle_raw_loader import RawTokenCache, TOKEN_SHAPE, pool_tokens
from cv_final_project.bottle_stream import StreamEpisode, stream_coverage, stream_features, stream_windows

PLAN_SHA = "a" * 64
VIDEO_SHA = "b" * 64


@pytest.fixture
def index(tmp_path):
    path = tmp_path / "index.json"
    tokens_path = tmp_path / "episodes" / "first" / "tokens.npy"
    tokens_path.parent.mkdir(parents=True)
    clips = np.lib.format.open_memmap(
        tokens_path, mode="w+", dtype=np.float16, shape=(4, *TOKEN_SHAPE),
    )
    for i in range(len(clips)):
        clips[i] = i
    clips.flush()
    with tokens_path.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
    path.write_text(json.dumps({
        "schema_version": 1,
        "plan_sha256": PLAN_SHA,
        "episodes": [{
            "episode_id": "first",
            "group_id": "scene",
            "split": "train",
            "frames_total": 53,
            "ends": [15, 25, 35, 45],
            "video_sha256": VIDEO_SHA,
            "path": "episodes/first/tokens.npy",
            "sha256": checksum,
        }],
    }))
    return path


@pytest.mark.parametrize(("pooling", "grid"), [
    ("global", 1), ("2x2", 2), ("4x4", 4), ("8x8", 8), ("16x16", 16),
])
def test_time_major_grid_pooling(pooling, grid):
    time, y, x = np.ogrid[:8, :16, :16]
    values = (256 * time + 16 * y + x).astype(np.float16)
    tokens = np.broadcast_to(values.reshape(-1, 1), TOKEN_SHAPE)
    result = pool_tokens(tokens, pooling)
    cell_width = 16 // grid
    centers = np.arange(grid) * cell_width + (cell_width - 1) / 2
    expected = 256 * 3.5 + 16 * centers[:, None] + centers[None, :]
    assert result.shape == (grid * grid * 1024,)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(
        result.reshape(grid, grid, 1024),
        np.broadcast_to(expected[:, :, None], (grid, grid, 1024)),
    )


def test_exact_lookup_and_pair_iterator(index, monkeypatch):
    original_open = np.lib.format.open_memmap
    opened = []

    def record_open(path, **kwargs):
        opened.append(path)
        return original_open(path, **kwargs)

    monkeypatch.setattr(np.lib.format, "open_memmap", record_open)
    cache = RawTokenCache(index, verify_digests=True, expected_plan_sha256=PLAN_SHA)
    assert not opened
    with pytest.raises(KeyError):
        cache.tokens("first", 44)
    with pytest.raises(KeyError):
        cache.tokens("first", 45.0)
    assert not opened

    raw = cache.tokens("first", 45)
    assert isinstance(raw, np.memmap)
    assert not raw.flags.writeable
    assert raw.shape == TOKEN_SHAPE
    assert pool_tokens(raw, "full") is raw
    assert raw[0, 0] == 3
    assert len(opened) == 1

    ten = list(cache.iter_pairs(10, split="train"))
    assert [(pair.current_end, pair.future_end) for pair in ten] == [(15, 25), (25, 35), (35, 45)]
    for i, pair in enumerate(ten):
        np.testing.assert_array_equal(pair.current, np.full(16 * 1024, i, np.float32))
        np.testing.assert_array_equal(pair.future, np.full(16 * 1024, i + 1, np.float32))
    twenty = list(cache.iter_pairs(20, pooling="full"))
    assert [(pair.current_end, pair.future_end) for pair in twenty] == [(15, 35), (25, 45)]
    assert all(isinstance(pair.future, np.memmap) for pair in twenty)
    assert not list(cache.iter_pairs(40))
    assert not list(cache.iter_pairs(10, split="validation"))
    with pytest.raises(ValueError, match="positive multiple"):
        list(cache.iter_pairs(5))
    assert len(opened) == 1


def test_matching_uses_reviewed_identities_and_exact_clip_bounds(index):
    cache = RawTokenCache(index)
    episodes = [StreamEpisode("first", "scene", 53, observed_through=52, video_sha256=VIDEO_SHA)]
    scene_ids = {"train": ["scene"]}
    clips = cache.matched_clips(episodes, scene_ids, pooling="global")
    windows = stream_windows(episodes, scene_ids, horizon_frames=10, stride_frames=10)
    assert list(clips) == [
        ("first", 0, 15), ("first", 10, 25), ("first", 20, 35), ("first", 30, 45),
    ]
    assert ("first", 1, 15) not in clips
    assert stream_coverage(windows, clips)["train"]["continue"]["both"] == 3
    assert stream_coverage(windows, clips)["train"]["unknown"]["current_only"] == 1
    batch = stream_features(windows, clips, "train", "oracle")
    assert batch.features.shape == (3, 2048)
    np.testing.assert_array_equal(batch.features[:, [0, 1024]], [[0, 1], [1, 2], [2, 3]])

    with pytest.raises(ValueError, match="reviewed footage differ"):
        cache.matched_clips(episodes, {"test": ["scene"]})
    with pytest.raises(ValueError, match="reviewed footage differ"):
        cache.matched_clips([StreamEpisode("first", "scene", 53, None)], scene_ids)


@pytest.mark.parametrize(("field", "value", "message"), [
    ("ends", [15, 25, 45], "clip ends"),
    ("ends", [15, 25, 35, 46], "clip ends"),
    ("split", "holdout", "unknown split"),
    ("path", "../tokens.npy", "token path"),
])
def test_rejects_invalid_index_fields(index, field, value, message):
    data = json.loads(index.read_text())
    data["episodes"][0][field] = value
    index.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=message):
        RawTokenCache(index)


@pytest.mark.parametrize(("change", "message"), [
    ({"video_sha256": "c" * 64}, "scene crosses splits"),
    ({"group_id": "other scene"}, "video crosses splits"),
])
def test_rejects_cross_split_identity(index, change, message):
    data = json.loads(index.read_text())
    data["episodes"].append({
        **data["episodes"][0], "episode_id": "second", "path": "other.npy", "split": "test",
        **change,
    })
    index.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=message):
        RawTokenCache(index)


def test_detects_mismatched_plan_file_digest_and_array(index):
    with pytest.raises(ValueError, match="plan digest mismatch"):
        RawTokenCache(index, expected_plan_sha256="f" * 64)

    tokens_path = index.parent / "episodes" / "first" / "tokens.npy"
    np.save(tokens_path, np.zeros((4, 2), dtype=np.float16))
    with pytest.raises(ValueError, match="raw token digest mismatch"):
        RawTokenCache(index, verify_digests=True)
    cache = RawTokenCache(index)
    with pytest.raises(ValueError, match="invalid raw token array"):
        cache.tokens("first", 15)
