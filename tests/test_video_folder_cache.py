import hashlib
import json
import shutil

import av
import numpy as np
import pytest

from cv_final_project.video import folder_cache


class _FakeEncoder:
    frames_per_clip = 3
    device = "cpu"
    model_id = "fixture"
    revision = "0" * 40

    def __init__(self):
        self.inputs = []

    def encode(self, clips):
        self.inputs.append(clips.copy())
        assert clips.dtype == np.uint8
        assert clips.shape[1:] == (3, 3, 4, 6)
        np.testing.assert_array_equal(clips[:, 0], clips[:, 2])
        return clips[:, 0, :, 0, 0].astype(np.float32)


def _video(path, values, *, fps=9, title="fixture"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w", format="matroska") as container:
        container.metadata["title"] = title
        stream = container.add_stream("ffv1", rate=fps)
        stream.width, stream.height, stream.pix_fmt = 6, 4, "gray"
        for value in values:
            frame = av.VideoFrame.from_ndarray(np.full((4, 6), value, np.uint8), format="gray")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _entry(root, path, count, offset):
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "fps": 9, "frame_count": count, "width": 6, "height": 4, "frame_offset": offset,
        "local_frame_range": [0, count - 1],
    }


def _record(root, split="train", sample_id="a", base=20):
    observed = root / split / "observed" / f"{sample_id}.mkv"
    future = root / split / "future" / f"{sample_id}.mkv"
    _video(observed, range(base, base + 5), title=sample_id)
    _video(future, range(base + 5, base + 8))
    return {
        "sample_id": sample_id,
        "trajectory_id": f"trajectory-{sample_id}",
        "split": split,
        "observed": _entry(root, observed, 5, 0),
        "future": _entry(root, future, 3, 5),
        "observed_clip_ranges": [[0, 2], [2, 4]],
        "cutoff_frame": 4,
        "target_frame": 6,
        "target_xy": [2.0, 2.5],
    }


def _manifest(root, *records):
    path = root / "source.json"
    path.write_text(json.dumps({"schema_version": 1, "records": records}))
    return path


def test_cache_orders_observations_and_keeps_future_separate(tmp_path):
    source = _manifest(tmp_path, _record(tmp_path), _record(tmp_path, "val", "b", 80))
    output, encoder = tmp_path / "cache", _FakeEncoder()
    report = folder_cache.cache_video_folder(
        tmp_path, output, encoder, source_manifest=source, include_future=True,
    )
    assert report == json.loads((output / "manifest.json").read_text())
    assert report["source_manifest_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert [item["sample_id"] for item in report["records"]] == ["a", "b"]
    entry = report["records"][0]
    assert entry["observed_path"] == "train/observed/a.mkv"
    assert len(entry["observed_window_sha256"]) == 64
    expected_latest = hashlib.sha256(b"[3,3,4,6]" + encoder.inputs[0][-1].tobytes()).hexdigest()
    assert entry["latest_clip_sha256"] == expected_latest
    assert entry["cutoff_frame"] == 4
    assert len(encoder.inputs) == 4
    with np.load(output / entry["file"], allow_pickle=False) as data:
        np.testing.assert_array_equal(data["observed_embeddings"], [[20, 21, 22], [22, 23, 24]])
        np.testing.assert_array_equal(data["future_embeddings"], [[25, 26, 27]])
        np.testing.assert_array_equal(data["observed_clip_ranges"], [[0, 2], [2, 4]])
        np.testing.assert_array_equal(data["future_clip_ranges"], [[5, 7]])
        np.testing.assert_array_equal(data["future_mask"], [True])
        assert data["future_mask"].dtype == np.bool_
        assert data["observed_embeddings"].dtype == np.float32
        assert data["future_embeddings"].dtype == np.float32
        assert data["sample_id"].item() == "a"


def test_future_opt_in_requires_and_checks_the_file(tmp_path):
    row = _record(tmp_path)
    source = _manifest(tmp_path, row)
    (tmp_path / row["future"]["path"]).unlink()
    encoder = _FakeEncoder()
    output = tmp_path / "cache"
    report = folder_cache.cache_video_folder(tmp_path, output, encoder, source_manifest=source)
    assert len(encoder.inputs) == 1
    entry = report["records"][0]
    assert entry["future_sha256"] is None
    with np.load(output / entry["file"], allow_pickle=False) as data:
        assert "future_embeddings" not in data and "future_mask" not in data
    with pytest.raises(ValueError, match="cannot read video"):
        folder_cache.cache_video_folder(
            tmp_path, tmp_path / "cache-aux", encoder, source_manifest=source, include_future=True,
        )
    assert not (tmp_path / "cache-aux" / "manifest.json").exists()


@pytest.mark.parametrize("fault,pattern", [
    ("observed-after-cutoff", "at or before"),
    ("bad-offset", "cutoff_frame \\+ 1"),
    ("bad-local-range", "valid local frame range"),
    ("future-as-observed", "future folder"),
    ("aliased-future", "future folder"),
    ("bad-observed-hash", "sha256 mismatch"),
    ("bad-future-hash", "sha256 mismatch"),
    ("future-missing", "future video required"),
    ("bad-trajectory-split", "trajectory spans multiple splits"),
    ("content-leakage", "duplicate decoded observed window"),
])
def test_rejects_invalid_manifest_or_cross_split_content(tmp_path, fault, pattern):
    a = _record(tmp_path)
    rows = [a]
    if fault == "observed-after-cutoff":
        a["observed_clip_ranges"][-1] = [3, 5]
    elif fault == "bad-offset":
        a["future"]["frame_offset"] = 4
    elif fault == "bad-local-range":
        a["observed"]["local_frame_range"] = [1, 4]
    elif fault == "future-as-observed":
        a["observed"]["path"] = a["future"]["path"]
    elif fault == "aliased-future":
        observed = tmp_path / a["observed"]["path"]
        observed.unlink()
        observed.symlink_to(tmp_path / a["future"]["path"])
    elif fault == "bad-observed-hash":
        a["observed"]["sha256"] = "0" * 64
    elif fault == "bad-future-hash":
        a["future"]["sha256"] = "0" * 64
    elif fault == "future-missing":
        a["future"] = None
    else:
        b = _record(tmp_path, "val", "b")
        if fault == "bad-trajectory-split":
            b["trajectory_id"] = a["trajectory_id"]
        else:
            assert a["observed"]["sha256"] != b["observed"]["sha256"]
        rows.append(b)
    source = _manifest(tmp_path, *rows)
    output = tmp_path / "cache"
    with pytest.raises(ValueError, match=pattern):
        folder_cache.cache_video_folder(
            tmp_path, output, _FakeEncoder(), source_manifest=source, include_future=True,
        )
    assert not (output / "manifest.json").exists()


def test_rejects_shared_latest_clip_with_different_history(tmp_path):
    a = _record(tmp_path)
    b = _record(tmp_path, "val", "b", 80)
    path = tmp_path / b["observed"]["path"]
    _video(path, [90, 91, 22, 23, 24])
    b["observed"] = _entry(tmp_path, path, 5, 0)
    source = _manifest(tmp_path, a, b)
    output = tmp_path / "cache"
    with pytest.raises(ValueError, match="duplicate decoded latest observed clip across splits"):
        folder_cache.cache_video_folder(tmp_path, output, _FakeEncoder(), source_manifest=source)
    assert not (output / "manifest.json").exists()


@pytest.mark.parametrize("alias", ["same-pair hardlink", "same-pair copy", "later future", "later observed"])
def test_rejects_identical_bytes_in_observed_and_future_roles(tmp_path, alias):
    a = _record(tmp_path)
    b = _record(tmp_path, "val", "b", 80)
    for row, base in ((a, 20), (b, 80)):
        path = tmp_path / row["observed"]["path"]
        _video(path, range(base, base + 3))
        row["observed"] = _entry(tmp_path, path, 3, 0)
        row["observed_clip_ranges"] = [[0, 2]]
        row["cutoff_frame"] = 2
        row["target_frame"] = 4
        row["future"]["frame_offset"] = 3

    if alias.startswith("same-pair"):
        original, alias_row, alias_role = a["observed"], a, "future"
    elif alias == "later future":
        original, alias_row, alias_role = a["observed"], b, "future"
    else:
        original, alias_row, alias_role = a["future"], b, "observed"
    original_path = tmp_path / original["path"]
    alias_path = tmp_path / alias_row[alias_role]["path"]
    alias_path.unlink()
    if alias == "same-pair hardlink":
        alias_path.hardlink_to(original_path)
    else:
        shutil.copyfile(original_path, alias_path)
    alias_row[alias_role]["sha256"] = original["sha256"]

    source = _manifest(tmp_path, a, b)
    output = tmp_path / "cache"
    with pytest.raises(ValueError, match="observed and future videos have identical encoded bytes"):
        folder_cache.cache_video_folder(
            tmp_path, output, _FakeEncoder(), source_manifest=source, include_future=True,
        )
    assert not (output / "manifest.json").exists()


def test_unlabeled_direct_discovery_is_sorted_and_skips_subfolders(tmp_path, monkeypatch):
    folder, output = tmp_path / "videos", tmp_path / "cache"
    _video(folder / "b.mkv", range(40, 45))
    _video(folder / "a.mkv", range(10, 15))
    (folder / "future").mkdir()
    (folder / "future" / "cannot-decode.mkv").touch()
    options = {}

    def load(**kwargs):
        options.update(kwargs)
        return _FakeEncoder()

    monkeypatch.setattr(folder_cache.FrozenVJEPAEncoder, "from_pretrained", load)
    args = [
        "--observed-folder", str(folder), "--output", str(output), "--fps", "9",
        "--observed-clip-range", "0", "2", "--observed-clip-range", "2", "4",
        "--cutoff-frame", "4",
    ]
    folder_cache.main(args)
    report = json.loads((output / "manifest.json").read_text())
    assert [entry["sample_id"] for entry in report["records"]] == ["a.mkv", "b.mkv"]
    assert report["source_manifest_sha256"] is None
    assert options["revision"] == folder_cache.MODEL_REVISION
    assert options["device"] == "cpu"
    with pytest.raises(SystemExit):
        folder_cache.main(args)


@pytest.mark.parametrize("length,fps,match", [(2, 9, "too short"), (5, 8, "cadence mismatch")])
def test_unlabeled_rejects_bad_video(tmp_path, length, fps, match):
    folder = tmp_path / "videos"
    _video(folder / "a.mkv", range(10, 10 + length), fps=fps)
    with pytest.raises(ValueError, match=match):
        folder_cache.cache_video_folder(
            folder, tmp_path / "cache", _FakeEncoder(), fps=9,
            observed_clip_ranges=[(0, 2), (2, 4)], cutoff_frame=4,
        )
