"""Saved-cache PyTorch contracts on tiny CPU fixtures; no encoder downloads."""

import hashlib
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cv_final_project.embedding_data import CachedEmbeddingDataset, make_cached_embedding_loaders
from cv_final_project.libero_embedding_data import LiberoEmbeddingDataset, make_libero_embedding_loaders
from cv_final_project.synthetic_video import export_paired_videos, paired_motion_config
from cv_final_project.video.data import Episode, WindowConfig, write_manifest
from cv_final_project.video.encoder import cache_features
from cv_final_project.video.folder_cache import cache_video_folder
from cv_final_project.video.server import write_rgb_video


class FakeEncoder:
    device, model_id, revision, frames_per_clip = "cpu", "test-encoder", "a" * 40, 64
    def __init__(self):
        self.calls = 0
    def encode(self, clips):
        self.calls += 1
        means = clips.mean(axis=(1, 2, 3, 4)).astype(np.float32)
        return np.stack([means + i for i in range(5)], axis=1)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")
    return path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assignments(tmp_path, caches, mapping=None, unit="episode"):
    if mapping is None:
        mapping = {"episode-0": "train", "episode-1": "train", "episode-2": "validation", "episode-3": "test"}
    return write(tmp_path / "splits.json", {"schema_version": 1, "cache_manifest_sha256s": [digest(p) for p in caches],
                                            "unit": unit, "assignments": mapping})


@pytest.fixture
def libero_cache(tmp_path):
    video = tmp_path / "shared.mp4"
    pixels = np.stack([np.full((16, 16, 3), i * 7, dtype=np.uint8) for i in range(32)])
    write_rgb_video(video, pixels, 10)
    tasks = ["stack", "stack", "place", "close"]
    episodes = [Episode(f"episode-{i}", "unassigned", tasks[i], "external", "shared.mp4",
                        tuple(np.arange(8) / 10), 10, i * 0.8) for i in range(4)]
    source = tmp_path / "episodes.json"
    write_manifest(source, episodes, {"kind": "test-recording"})
    config = WindowConfig(frames_per_clip=2, context_clips=2, context_stride=1,
                          window_stride=1, future_offsets_seconds=(0.1, 0.2, 0.4))
    encoder = FakeEncoder()
    root = tmp_path / "cache"
    cache_features(source, config, "unassigned", encoder, root)
    manifest = root / "manifest.json"
    splits = assignments(tmp_path, [manifest])
    return source, manifest, splits, encoder


def dataset(fixture, **kwargs):
    source, cache, splits, _ = fixture
    return LiberoEmbeddingDataset(source, cache, split="train", split_manifest=splits, **kwargs)


def test_matches_existing_cache_writer_without_reading_video_or_encoder(libero_cache):
    source, cache, splits, encoder = libero_cache
    (source.parent / "shared.mp4").unlink()
    calls = encoder.calls
    data = dataset(libero_cache)
    assert isinstance(data, torch.utils.data.Dataset) and len(data) == 12
    sample = data[0]
    assert set(sample) == {"observed_embeddings", "future_embeddings", "future_mask", "metadata"}
    assert sample["observed_embeddings"].shape == (2, 5)
    assert sample["future_embeddings"].shape == (3, 5)
    assert sample["future_mask"].dtype == torch.bool
    assert sample["observed_embeddings"].dtype == torch.float32
    assert sample["observed_embeddings"].device.type == "cpu"
    assert sample["metadata"]["episode_id"] == "episode-0"
    assert sample["metadata"]["sample_id"] == "episode-0/window-00000000"
    assert sample["metadata"]["cutoff_seconds"] == pytest.approx(0.2)
    assert np.all(sample["metadata"]["future_times"][sample["future_mask"].numpy(), 0] > 0.2)
    assert encoder.calls == calls
    assert data.provenance["source_manifest_sha256"] == digest(source)
    assert "target_xy" not in sample and "target" not in sample


def test_factory_batching_seed_order_and_episode_groups(libero_cache):
    source, cache, splits, _ = libero_cache
    def loaders(seed):
        return make_libero_embedding_loaders(source, cache, split_manifest=splits, batch_size=5, seed=seed)
    first, repeat, different = loaders(7), loaders(7), loaders(21)
    def order(loader):
        return [sid for batch in loader for sid in batch["metadata"]["sample_id"]]
    assert order(first[0]) == order(repeat[0])
    assert order(loaders(7)[0]) != order(different[0])
    assert order(first[1]) == order(different[1])
    assert order(first[2]) == order(different[2])
    batches = list(loaders(7)[0])
    assert [len(b["observed_embeddings"]) for b in batches] == [5, 5, 2]
    assert batches[0]["observed_embeddings"].shape == (5, 2, 5)
    assert batches[0]["future_embeddings"].shape == (5, 3, 5)
    groups = [{m["metadata"]["episode_id"] for m in loader.dataset} for loader in first]
    assert not groups[0] & groups[1] and not groups[1] & groups[2] and not groups[0] & groups[2]


def test_task_holdout_is_explicit_and_does_not_reencode(libero_cache, tmp_path):
    source, cache, _, encoder = libero_cache
    split_file = assignments(tmp_path, [cache], {"stack": "train", "place": "validation", "close": "test"}, "task")
    calls = encoder.calls
    loaders = make_libero_embedding_loaders(source, cache, split_manifest=split_file, batch_size=4)
    assert [{s["metadata"]["task"] for s in loader.dataset} for loader in loaders] == [{"stack"}, {"place"}, {"close"}]
    assert encoder.calls == calls


def test_padding_masks_and_strict_future_gate(libero_cache):
    data = dataset(libero_cache)
    tail = data[5]
    assert not tail["future_mask"].any()
    assert not tail["future_embeddings"].any()
    assert np.isnan(tail["metadata"]["future_times"]).all()
    strict = dataset(libero_cache, require_future=True)
    assert strict[0]["future_mask"].any()
    with pytest.raises(ValueError, match="at least one"):
        strict[5]


def test_explicit_targets_are_separate_and_cache_bound(libero_cache, tmp_path):
    _, cache, _, _ = libero_cache
    data = dataset(libero_cache)
    # Include every cached window, not just train. No implicit negatives.
    rows = []
    report = read(cache)
    for record in report["windows"]:
        sid = f'{record["episode_id"]}/window-{record["window_start_frame"]:08d}'
        rows.append({"sample_id": sid, "target": float(record["window_start_frame"] % 2)})
    target_file = write(tmp_path / "targets.json", {"schema_version": 1,
                        "cache_manifest_sha256s": [digest(cache)],
                        "definition": "TEST annotation only, not inferred from simulator/task text", "records": rows})
    labeled = dataset(libero_cache, target_manifest=target_file)
    assert labeled[0]["target"].shape == () and labeled[0]["target"].dtype == torch.float32
    assert labeled[1]["target"].item() == 1
    assert "target" not in data[0]
    spec = read(target_file)
    spec["records"].pop()
    write(target_file, spec)
    with pytest.raises(ValueError, match="exactly all"):
        dataset(libero_cache, target_manifest=target_file)


@pytest.mark.parametrize("fault", ["id", "timing", "dtype", "nonfinite", "mask", "padding"])
def test_corrupt_or_swapped_payload_fails_at_access(libero_cache, fault):
    _, cache, _, _ = libero_cache
    index = 5 if fault == "padding" else 1
    path = cache.parent / read(cache)["windows"][index]["file"]
    with np.load(path, allow_pickle=False) as stored:
        values = {key: stored[key] for key in stored.files}
    if fault == "id":
        values["episode_id"] = np.asarray("episode-1")
    elif fault == "timing":
        values["observed_times"][0, 0] += 0.1
    elif fault == "dtype":
        values["observed_embeddings"] = values["observed_embeddings"].astype(np.float64)
    elif fault == "nonfinite":
        values["observed_embeddings"][0, 0] = np.inf
    elif fault == "mask":
        values["future_mask"] = np.zeros(3, dtype=bool)
    else:
        values["future_embeddings"][0] = 1
    np.savez_compressed(path, **values)
    data = dataset(libero_cache)
    with pytest.raises(ValueError):
        data[index]


def test_source_or_sidecar_mismatch_is_not_silently_accepted(libero_cache):
    source, cache, split_file, _ = libero_cache
    source.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="exact source"):
        dataset(libero_cache)
    # Restore the exact original bytes before testing independent sidecar binding.
    source.write_bytes(source.read_bytes()[:-1])
    spec = read(split_file)
    spec["cache_manifest_sha256s"] = ["f" * 64]
    write(split_file, spec)
    with pytest.raises(ValueError, match="inventory"):
        dataset(libero_cache)


def test_no_silent_split_selection_and_no_window_random_split(libero_cache):
    source, cache, split_file, _ = libero_cache
    assert len(LiberoEmbeddingDataset(source, cache, split="unassigned")) == 24
    with pytest.raises(ValueError, match="no examples"):
        LiberoEmbeddingDataset(source, cache, split="train")
    spec = read(split_file)
    spec["assignments"].pop("episode-3")
    write(split_file, spec)
    with pytest.raises(ValueError, match="exactly all"):
        dataset(libero_cache)


def test_aliases_and_model_profile_mixes_are_rejected(libero_cache):
    source, cache, _, _ = libero_cache
    report = read(cache)
    report["windows"][1]["file"] = report["windows"][0]["file"]
    altered = write(cache.parent / "alias.json", report)
    with pytest.raises(ValueError, match="aliased"):
        LiberoEmbeddingDataset(source, altered, split="unassigned")
    report["model_revision"] = "b" * 40
    other = write(cache.parent / "other.json", report)
    with pytest.raises(ValueError, match="mix encoder"):
        LiberoEmbeddingDataset(source, [cache, other], split="unassigned")


def test_overlap_in_shared_video_is_rejected_across_splits(libero_cache):
    source, cache, split_file, _ = libero_cache
    raw = read(source)
    raw["episodes"][2]["video_offset_seconds"] = 0.3
    write(source, raw)
    report = read(cache)
    report["manifest_sha256"] = digest(source)
    write(cache, report)
    split_spec = read(split_file)
    split_spec["cache_manifest_sha256s"] = [digest(cache)]
    write(split_file, split_spec)
    with pytest.raises(ValueError, match="overlap across splits"):
        dataset(libero_cache)


def test_multiple_completed_cache_manifests(libero_cache, tmp_path):
    source, cache, _, _ = libero_cache
    report = read(cache)
    parts = []
    for index, selected in enumerate((report["windows"][:12], report["windows"][12:])):
        part = dict(report, windows=selected, cached_windows=len(selected))
        parts.append(write(cache.parent / f"part-{index}.json", part))
    splits = assignments(tmp_path, parts)
    train, validation, test = make_libero_embedding_loaders(source, (p for p in parts), split_manifest=splits, batch_size=5)
    assert [len(x.dataset) for x in (train, validation, test)] == [12, 6, 6]


@pytest.fixture
def folder_cache(tmp_path):
    config = paired_motion_config({"splits": [
        {"name": "train", "size": 2, "speed_min": 1, "speed_max": 2},
        {"name": "validation", "size": 1, "speed_min": 1, "speed_max": 2},
        {"name": "test", "size": 1, "speed_min": 1, "speed_max": 2},
    ]})
    videos = tmp_path / "videos"
    export_paired_videos(config, videos)
    output = tmp_path / "folder-cache"
    cache_video_folder(videos, output, FakeEncoder(), source_manifest=videos / "manifest.json", include_future=True)
    return videos / "manifest.json", output / "manifest.json"


def test_common_reader_accepts_actual_folder_embedder_without_xy_assumptions(folder_cache):
    source, cache = folder_cache
    train, validation, test = make_cached_embedding_loaders(cache, source_manifest=source, batch_size=3)
    sample = train.dataset[0]
    assert sample["observed_embeddings"].shape == (2, 5)
    assert sample["future_embeddings"].shape == (1, 5)
    assert "target_xy" not in sample and "target" not in sample
    assert [len(loader.dataset) for loader in (train, validation, test)] == [2, 1, 1]
    batch = next(iter(train))
    assert batch["observed_embeddings"].shape == (2, 2, 5)
    assert batch["metadata"]["observed_clip_ranges"].shape == (2, 2, 2)


def test_common_reader_supports_observed_only_unlabeled_cache(folder_cache, tmp_path):
    source, _ = folder_cache
    output = tmp_path / "unlabeled-cache"
    cache_video_folder(source.parent / "train/observed", output, FakeEncoder(), fps=9,
                       observed_clip_ranges=[(0, 63), (9, 72)], cutoff_frame=72)
    data = CachedEmbeddingDataset(output / "manifest.json", split="unlabeled")
    assert len(data) == 2
    assert set(data[0]) == {"observed_embeddings", "metadata"}
    with pytest.raises(ValueError, match="supervision"):
        # Declare observed-only mode but smuggle an auxiliary array into its NPZ.
        path = output / "00000000.npz"
        with np.load(path, allow_pickle=False) as original:
            values = {k: original[k] for k in original.files}
        np.savez_compressed(path, **values, future_mask=np.ones(1, dtype=bool))
        data[0]


def test_cpu_worker_and_single_process_loader_agree(libero_cache):
    source, cache, splits, _ = libero_cache
    def order(workers):
        train, _, _ = make_libero_embedding_loaders(source, cache, split_manifest=splits,
                                                   batch_size=3, seed=11, num_workers=workers)
        result = []
        for batch in train:
            assert batch["observed_embeddings"].device.type == "cpu"
            result.extend(batch["metadata"]["sample_id"])
        return result
    assert order(0) == order(1)


@pytest.mark.parametrize("fault,match", [
    ("start", "window start"), ("episode", "episode/split"),
    ("count", "cached_windows"), ("future-count", "valid target count"),
    ("path", "inside"),
])
def test_bad_libero_index_is_rejected_before_payloads(libero_cache, fault, match):
    source, cache, _, _ = libero_cache
    report = read(cache)
    if fault == "start":
        report["windows"][0]["window_start_frame"] = 100
    elif fault == "episode":
        report["windows"][0]["episode_id"] = "not-in-source"
    elif fault == "count":
        report["cached_windows"] -= 1
    elif fault == "future-count":
        report["windows"][0]["valid_future_targets"] = 0
    else:
        report["windows"][0]["file"] = "../outside.npz"
    altered = write(cache.parent / "broken-index.json", report)
    with pytest.raises(ValueError, match=match):
        LiberoEmbeddingDataset(source, altered, split="unassigned")


def test_common_source_timing_is_bound_without_requiring_xy_labels(folder_cache):
    source, cache = folder_cache
    report = read(cache)
    report["records"][0]["cutoff_frame"] += 1
    report["records"][0]["observed_clip_ranges"][-1] = [10, 73]
    report["records"][0]["future_clip_range"] = [74, 137]
    altered = write(cache.parent / "wrong-timing.json", report)
    with pytest.raises(ValueError, match="source/cache observed timing"):
        CachedEmbeddingDataset(altered, source_manifest=source, split="train")


@pytest.mark.parametrize("fault", ["nonfinite", "inconsistent-shape"])
def test_explicit_targets_reject_invalid_numbers_or_batch_shapes(libero_cache, tmp_path, fault):
    _, cache, _, _ = libero_cache
    records = [{"sample_id": f'{w["episode_id"]}/window-{w["window_start_frame"]:08d}', "target": 0.0}
               for w in read(cache)["windows"]]
    records[-1]["target"] = float("nan") if fault == "nonfinite" else [0.0, 1.0]
    labels = write(tmp_path / "bad-targets.json", {"schema_version": 1,
                   "cache_manifest_sha256s": [digest(cache)], "definition": "TEST labels", "records": records})
    with pytest.raises(ValueError, match="finite float32"):
        dataset(libero_cache, target_manifest=labels)


@pytest.mark.parametrize("offset", [1e-10, 1e300])
def test_future_offsets_cannot_round_to_current_frame_or_overflow(libero_cache, offset):
    source, cache, _, _ = libero_cache
    report = read(cache)
    report["window_config"]["future_offsets_seconds"] = [offset] if offset > 1 else [offset, 0.2, 0.4]
    altered = write(cache.parent / "bad-offsets.json", report)
    with pytest.raises(ValueError, match="positive representable"):
        LiberoEmbeddingDataset(source, altered, split="unassigned")
