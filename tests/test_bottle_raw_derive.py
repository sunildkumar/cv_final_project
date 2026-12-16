import hashlib
import json

import numpy as np
import pytest

pytest.importorskip("torch")

from cv_final_project.bottle_raw_derive import derive_cache
from cv_final_project.bottle_raw_loader import TOKEN_SHAPE, pool_tokens


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@pytest.fixture
def raw_index(tmp_path):
    root = tmp_path / "raw"
    root.mkdir()
    episodes = []
    time, y, x = np.ogrid[:8, :16, :16]
    tokens = np.broadcast_to((13 * time + 4 * y - x).reshape(-1, 1), TOKEN_SHAPE)
    for i, (episode, count, split) in enumerate((("z", 2, "train"), ("a", 1, "validation"))):
        path = root / f"{episode}.npy"
        array = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.float16, shape=(count, *TOKEN_SHAPE),
        )
        for clip in range(count):
            array[clip] = tokens + i * 100 + clip * 10
        array.flush()
        episodes.append({
            "episode_id": episode,
            "group_id": f"scene-{episode}",
            "split": split,
            "frames_total": 16 + 10 * (count - 1),
            "ends": list(range(15, 15 + 10 * count, 10)),
            "video_sha256": str(i) * 64,
            "path": path.name,
            "sha256": sha256(path),
        })
    path = root / "index.json"
    path.write_text(json.dumps({"schema_version": 1, "plan_sha256": "a" * 64, "episodes": episodes}))
    return path


def test_derive_pooling_chronology_and_provenance(raw_index, tmp_path):
    output = tmp_path / "derived"
    index_path = derive_cache(raw_index, sha256(raw_index), output, workers=2)
    assert index_path == output / "index.json"
    index = json.loads(index_path.read_text())
    assert index["raw_index_sha256"] == sha256(raw_index)
    assert index["plan_sha256"] == "a" * 64
    assert index["stride_frames"] == 10
    assert index["frames_per_clip"] == 16
    rows = index["episodes"]
    assert [(row["episode_id"], row["split"], row["ends"], row["row_start"], row["row_stop"])
            for row in rows] == [("z", "train", [15, 25], 0, 2), ("a", "validation", [15], 2, 3)]

    arrays = {}
    for name, spec in index["representations"].items():
        path = output / spec["path"]
        assert spec["sha256"] == sha256(path)
        arrays[name] = np.load(path, mmap_mode="r", allow_pickle=False)
        assert list(arrays[name].shape) == spec["shape"]
        assert arrays[name].dtype == np.float32

    for row in rows:
        path = raw_index.parent / f"{row['episode_id']}.npy"
        assert row["raw_tokens_sha256"] == sha256(path)
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
        for name, values in arrays.items():
            expected = np.stack([pool_tokens(clip, name) for clip in raw])
            np.testing.assert_array_equal(values[row["row_start"]:row["row_stop"]], expected)


def test_checksum_failure_leaves_no_published_cache(raw_index, tmp_path):
    output = tmp_path / "derived"
    array = np.load(raw_index.parent / "z.npy", mmap_mode="r+", allow_pickle=False)
    array[0, 0, 0] = 300
    array.flush()
    with pytest.raises(ValueError, match="raw token digest mismatch: z"):
        derive_cache(raw_index, sha256(raw_index), output, workers=2)
    assert not output.exists()
    assert not list(tmp_path.glob(".derived-*"))


def test_derive_requires_matching_index_and_unused_destination(raw_index, tmp_path):
    output = tmp_path / "derived"
    with pytest.raises(ValueError, match="raw index digest mismatch"):
        derive_cache(raw_index, "c" * 64, output)
    assert not output.exists()
    output.mkdir()
    with pytest.raises(FileExistsError):
        derive_cache(raw_index, sha256(raw_index), output)
