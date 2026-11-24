"""CPU contract checks for the synthetic pilot's saved embedding dataset."""

import hashlib
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cv_final_project.synthetic_embedding_data import (
    SyntheticEmbeddingDataset,
    make_synthetic_embedding_loaders,
)


def _hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _save(tmp_path, source, cache):
    source_path = tmp_path / "source.json"
    source_path.write_text(json.dumps(source))
    cache["source_manifest_sha256"] = hashlib.sha256(source_path.read_bytes()).hexdigest()
    cache_path = tmp_path / "cache.json"
    cache_path.write_text(json.dumps(cache))
    return source_path, cache_path


def _payload(record, *, future=False):
    arrays = {
        "observed_embeddings": np.ones((2, 3), dtype=np.float32),
        "sample_id": np.asarray(record["sample_id"]),
        "observed_clip_ranges": np.asarray(record["observed_clip_ranges"]),
        "cutoff_frame": np.asarray(record["cutoff_frame"]),
    }
    if future:
        arrays.update(
            future_embeddings=np.full((1, 3), 2, dtype=np.float32),
            future_mask=np.asarray([True]),
            future_clip_ranges=np.asarray([[73, 136]]),
        )
    return arrays


def _fixture(tmp_path, *, future=False, splits=("train", "train", "train", "test")):
    source, cache = ({"schema_version": 1, "records": []} for _ in range(2))
    for index, split in enumerate(splits):
        sample_id = f"sample-{index}"
        identity = {"sample_id": sample_id, "trajectory_id": f"traj-{index}", "split": split}
        timing = {"observed_clip_ranges": [[0, 63], [9, 72]], "cutoff_frame": 72}
        geometry = {"fps": 9, "width": 81, "height": 41}
        observed_digest, future_digest = _hash(f"observed-{index}"), _hash(f"future-{index}")
        source["records"].append(
            {
                **identity,
                **timing,
                "target_frame": 99,
                "target_xy": [20.0, 30.0],
                "observed": {
                    **geometry, "path": f"{split}/observed/{sample_id}.mp4",
                    "sha256": observed_digest, "frame_offset": 0, "frame_count": 73,
                },
                "future": {
                    **geometry, "path": f"{split}/future/{sample_id}.mp4",
                    "sha256": future_digest, "frame_offset": 73, "frame_count": 64,
                },
            }
        )
        cache_row = {
            **identity,
            **timing,
            "observed_sha256": observed_digest,
            "future_sha256": future_digest if future else None,
            "observed_window_sha256": _hash(f"decoded-{index}"),
            "latest_clip_sha256": _hash(f"latest-{index}"),
            "file": f"{sample_id}.npz",
        }
        cache["records"].append(cache_row)
        np.savez(tmp_path / cache_row["file"], **_payload(cache_row, future=future))
    return source, cache


@pytest.mark.parametrize("future", [False, True])
def test_batches_normalize_xy_and_keep_optional_targets_separate(tmp_path, future):
    source, cache = _fixture(
        tmp_path, future=future, splits=("train", "train", "train", "validation", "test")
    )
    paths = _save(tmp_path, source, cache)
    train, _, _ = make_synthetic_embedding_loaders(
        *paths, batch_size=2, require_future=future
    )
    first, last = train

    assert len(train.dataset) == 3
    assert first["observed_embeddings"].shape == (2, 2, 3)
    assert last["observed_embeddings"].shape == (1, 2, 3)
    assert first["target_xy"].dtype == torch.float32
    assert first["target_xy"].device.type == "cpu"
    torch.testing.assert_close(
        first["target_xy"], torch.tensor([[0.25, 0.75], [0.25, 0.75]], device="cpu")
    )
    assert last["target_xy"].shape == (1, 2)
    assert sorted(first["metadata"]["sample_id"] + last["metadata"]["sample_id"]) == [
        "sample-0", "sample-1", "sample-2"
    ]
    assert ("future_embeddings" in first) is future
    assert ("future_mask" in first) is future
    if future:
        assert first["future_embeddings"].shape == (2, 1, 3)
        assert first["future_mask"].dtype == torch.bool
        assert first["future_mask"].shape == (2, 1)
        assert torch.all(first["future_embeddings"] == 2)
    else:
        with pytest.raises(ValueError, match="require_future"):
            SyntheticEmbeddingDataset(*paths, split="train", require_future=True)


def test_train_order_is_reproducible_and_evaluation_keeps_source_order(tmp_path):
    source, cache = _fixture(
        tmp_path, splits=("train",) * 6 + ("validation",) * 3 + ("test",) * 3
    )
    cache["records"].reverse()
    paths = _save(tmp_path, source, cache)

    def batches(loader):
        return [batch["metadata"]["sample_id"] for batch in loader]

    first = make_synthetic_embedding_loaders(*paths, batch_size=2, seed=11)
    repeat = make_synthetic_embedding_loaders(*paths, batch_size=2, seed=11)
    different = make_synthetic_embedding_loaders(*paths, batch_size=2, seed=27)
    train_batches = batches(first[0])
    assert train_batches == batches(repeat[0])
    assert train_batches != batches(different[0])
    assert sorted(sample for batch in train_batches for sample in batch) == [
        f"sample-{index}" for index in range(6)
    ]
    for loaders in (first, different):
        assert batches(loaders[1]) == [["sample-6", "sample-7"], ["sample-8"]]
        assert batches(loaders[2]) == [["sample-9", "sample-10"], ["sample-11"]]


def test_source_manifest_hash_is_byte_exact(tmp_path):
    source, cache = _fixture(tmp_path)
    source_path, cache_path = _save(tmp_path, source, cache)
    source_path.write_bytes(source_path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="source_manifest_sha256"):
        SyntheticEmbeddingDataset(source_path, cache_path, split="train")


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda source, cache: cache.pop(), "inexact source/cache join"),
        (lambda source, cache: source.append(source[0]), "duplicate sample ID"),
        (lambda source, cache: cache.append(cache[0]), "duplicate sample ID"),
        (lambda source, cache: cache[-1].update(split="train"), "split mismatch"),
        (lambda source, cache: cache[-1].update(trajectory_id="other"), "trajectory_id mismatch"),
        (lambda source, cache: cache[-1].update(observed_sha256=_hash("other")), "observed_sha256"),
        (lambda source, cache: cache[-1].update(future_sha256=_hash("other")), "future_sha256"),
        (lambda source, cache: cache[-1].update(cutoff_frame=71), "observed timing mismatch"),
        (lambda source, cache: cache[-1].update(future_clip_range=[72, 135]), "future clip timing"),
        (lambda source, cache: cache[-1].update(file="../escaped.npz"), "manifest directory"),
        (lambda source, cache: cache[-1].update(file=cache[0]["file"]), "duplicate cache file"),
        (lambda source, cache: source[-1]["observed"].update(path="../escaped"), "manifest directory"),
        (lambda source, cache: source[-1]["observed"].update(width=1), "width"),
        (lambda source, cache: source[-1]["future"].update(frame_offset=74), "follow cutoff"),
        (lambda source, cache: source[-1].update(target_frame=98), r"\+3 seconds"),
        (lambda source, cache: source[-1].update(target_xy=[20, 41]), "inside the native canvas"),
        (lambda source, cache: source[-1].update(target_xy=[20, float("nan")]), "finite"),
    ],
)
def test_rejects_bad_joins_and_labels_even_outside_requested_split(tmp_path, mutate, message):
    source, cache = _fixture(tmp_path, future=True)
    mutate(source["records"], cache["records"])
    with pytest.raises(ValueError, match=message):
        SyntheticEmbeddingDataset(*_save(tmp_path, source, cache), split="train")


@pytest.mark.parametrize("kind", ["trajectory", "decoded", "latest_clip", "observed", "path"])
def test_rejects_cross_split_reuse_with_distinct_samples(tmp_path, kind):
    source, cache = _fixture(tmp_path)
    labels, encoded = source["records"], cache["records"]
    if kind == "trajectory":
        labels[-1]["trajectory_id"] = encoded[-1]["trajectory_id"] = labels[0]["trajectory_id"]
    elif kind == "decoded":
        encoded[-1]["observed_window_sha256"] = encoded[0]["observed_window_sha256"]
    elif kind == "latest_clip":
        encoded[-1]["latest_clip_sha256"] = encoded[0]["latest_clip_sha256"]
    elif kind == "observed":
        labels[-1]["observed"]["sha256"] = encoded[-1]["observed_sha256"] = encoded[0]["observed_sha256"]
    else:
        labels[-1]["observed"]["path"] = labels[0]["observed"]["path"]
    with pytest.raises(ValueError, match="appears across splits"):
        SyntheticEmbeddingDataset(*_save(tmp_path, source, cache), split="train")


def test_rejects_reusing_an_observed_video_as_future_supervision(tmp_path):
    source, cache = _fixture(tmp_path, future=True)
    digest = source["records"][0]["observed"]["sha256"]
    source["records"][-1]["future"]["sha256"] = digest
    cache["records"][-1]["future_sha256"] = digest
    with pytest.raises(ValueError, match="reused across observed and future"):
        SyntheticEmbeddingDataset(*_save(tmp_path, source, cache), split="train")


@pytest.mark.parametrize(
    ("key", "array", "match"),
    [
        ("observed_embeddings", np.ones((1, 3), dtype=np.float32), "declared ranges"),
        ("observed_embeddings", np.ones((2, 4), dtype=np.float32), "differ within the split"),
        ("observed_embeddings", np.ones((2, 3), dtype=np.float64), "finite float32"),
        ("observed_embeddings", np.full((2, 3), np.inf, dtype=np.float32), "finite float32"),
        ("future_embeddings", np.ones((1, 4), dtype=np.float32), "future_embeddings"),
        ("future_mask", np.asarray([1]), "boolean"),
        ("sample_id", np.asarray("different"), "payload sample_id"),
        ("cutoff_frame", np.asarray(71), "payload cutoff_frame"),
        ("cutoff_frame", np.asarray(72.0), "payload cutoff_frame"),
        ("observed_clip_ranges", np.asarray([[1, 64], [9, 72]]), "payload observed_clip_ranges"),
        ("future_clip_ranges", np.asarray([[72, 135]]), "declared future range"),
        ("future_clip_ranges", np.asarray([[74, 136]]), "declared future range"),
        ("future_clip_ranges", np.asarray([[73, 135]]), "declared future range"),
    ],
)
def test_invalid_payloads_fail_when_a_sample_is_accessed(tmp_path, key, array, match):
    source, cache = _fixture(tmp_path, future=True)
    row = cache["records"][1]
    arrays = _payload(row, future=True)
    arrays[key] = array
    if match == "differ within the split":
        arrays["future_embeddings"] = np.ones((1, 4), dtype=np.float32)
    np.savez(tmp_path / row["file"], **arrays)
    dataset = SyntheticEmbeddingDataset(*_save(tmp_path, source, cache), split="train")
    with pytest.raises(ValueError, match=match):
        dataset[1]


@pytest.mark.parametrize("key", ["sample_id", "observed_clip_ranges", "cutoff_frame", "future_clip_ranges"])
def test_requires_emitted_payload_identity_and_timing_fields(tmp_path, key):
    source, cache = _fixture(tmp_path, future=True)
    row = cache["records"][1]
    arrays = _payload(row, future=True)
    del arrays[key]
    np.savez(tmp_path / row["file"], **arrays)
    dataset = SyntheticEmbeddingDataset(*_save(tmp_path, source, cache), split="train")
    with pytest.raises(ValueError, match=f"requires {key}"):
        dataset[1]


def test_auxiliary_mask_is_preserved_and_joint_gate_rejects_missing_target(tmp_path):
    source, cache = _fixture(tmp_path, future=True)
    row = cache["records"][1]
    arrays = _payload(row, future=True)
    arrays["future_mask"] = np.asarray([False])
    np.savez(tmp_path / row["file"], **arrays)
    paths = _save(tmp_path, source, cache)
    assert not SyntheticEmbeddingDataset(*paths, split="train")[1]["future_mask"].item()
    joint = SyntheticEmbeddingDataset(*paths, split="train", require_future=True)
    with pytest.raises(ValueError, match="one valid future target"):
        joint[1]
