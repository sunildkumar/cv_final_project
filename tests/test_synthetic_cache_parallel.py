import json
from zipfile import ZipFile

import numpy as np
import pytest

from cv_final_project import synthetic_cache_parallel as parallel
from cv_final_project import synthetic_cache_pilot as pilot
from cv_final_project.synthetic_video import export_paired_videos, paired_motion_config
from cv_final_project.video.folder_cache import cache_video_folder


class FakeEncoder:
    frames_per_clip = 64
    device = "cpu"
    model_id = parallel.MODEL_ID
    revision = parallel.MODEL_REVISION

    def __init__(self, batch_size):
        self.clip_batch_size = batch_size

    def encode(self, clips):
        values = clips.mean(axis=(1, 2, 3, 4), dtype=np.float32)
        return np.repeat(values[:, None], 1024, axis=1)


@pytest.fixture
def pilot_parts(tmp_path, monkeypatch):
    sizes = {"train": 2, "validation": 1, "test": 1}
    monkeypatch.setattr(pilot, "PILOT_SPLITS", sizes)
    config = paired_motion_config({"splits": [
        {"name": name, "size": size, "speed_min": 1.0, "speed_max": 2.0}
        for name, size in sizes.items()
    ]})
    source = tmp_path / "videos/manifest.json"
    export_paired_videos(config, source.parent)
    digest = parallel._sha256(source)
    producer = "1" * 40
    identity = dict.fromkeys((
        "boot_id", "host", "encoder_lock_sha256", "nvidia_driver", "python", "python_executable",
        "torch", "torchvision", "transformers", "cuda_runtime", "uv",
    ), "fixture")
    identity.update(gpu_uuid="GPU-lead", source_commit=producer)
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    cache_video_folder(
        source.parent, legacy / "embeddings", FakeEncoder(1), source_manifest=source,
        include_future=True, benchmark_train_count=1,
    )
    (legacy / "embeddings/manifest.json").unlink()
    (legacy / "embeddings/00000001.npz").write_bytes(b"unfinished archive")
    parallel._publish(legacy / "cache-pilot.json", {
        **identity, **pilot.PROFILE, "mode": "full", "status": "started",
        "source_commit": parallel.LEGACY_COMMIT, "source_manifest_sha256": digest,
    })
    return source, digest, identity, legacy


def _make_parts(tmp_path, pilot_parts):
    source, digest, identity, legacy = pilot_parts
    recovery = tmp_path / "recovered"
    recovered = parallel.recover(source, legacy, recovery, digest)
    lead, secondary = tmp_path / "lead", tmp_path / "secondary"
    parallel.shard(source, lead, digest, 1, 3, None, 2, lambda: FakeEncoder(2), identity)
    parallel.shard(source, secondary, digest, 3, 4, None, 4, lambda: FakeEncoder(4),
                   {**identity, "gpu_uuid": "GPU-secondary"})
    return recovery, lead, secondary, recovered


def test_resume_prefix_and_final_cache(tmp_path, pilot_parts):
    source, digest, identity, legacy = pilot_parts
    old_bytes = (legacy / "embeddings/00000000.npz").read_bytes()
    recovery, lead, secondary, recovered = _make_parts(tmp_path, pilot_parts)
    assert recovered["examples"] == 1
    assert recovered["ignored_terminal_archive"] == "00000001.npz"
    assert (recovery / "embeddings/00000000.npz").read_bytes() == old_bytes
    final = tmp_path / "final"

    def finalize(parts):
        return parallel.finalize(source, final, parts, digest, identity["source_commit"],
                                 identity["boot_id"], identity["gpu_uuid"])

    with pytest.raises(ValueError, match="lacks 1 source samples"):
        finalize([recovery, lead])
    with pytest.raises(ValueError, match="duplicated sample ID"):
        finalize([recovery, lead, lead, secondary])
    manifest_path = secondary / "embeddings/manifest.json"
    part_report = secondary / "cache-pilot.json"
    saved = manifest_path.read_bytes(), part_report.read_bytes()
    manifest = json.loads(manifest_path.read_text())
    report = json.loads(part_report.read_text())
    original_row = json.loads((recovery / "embeddings/manifest.json").read_text())["records"][0]
    manifest["records"][0]["latest_clip_sha256"] = original_row["latest_clip_sha256"]
    parallel._publish(manifest_path, manifest)
    report["cache_manifest_sha256"] = parallel._sha256(manifest_path)
    parallel._publish(part_report, report)
    with pytest.raises(ValueError, match="cross-split duplicate latest_clip_sha256"):
        finalize([recovery, lead, secondary])
    manifest_path.write_bytes(saved[0])
    part_report.write_bytes(saved[1])

    report = finalize([secondary, recovery, lead])
    assert report["split_counts"] == {"train": 2, "validation": 1, "test": 1}
    assert report["worker_gpu_uuids"] == ["GPU-lead", "GPU-secondary"]
    assert (final / "embeddings/00000000.npz").read_bytes() == old_bytes
    assert (legacy / "embeddings/00000001.npz").read_bytes() == b"unfinished archive"
    assert (legacy / "embeddings/00000000.npz").read_bytes() == old_bytes
    rows = json.loads((final / "embeddings/manifest.json").read_text())["records"]
    assert [row["sample_id"] for row in rows] == [
        row["sample_id"] for row in json.loads(source.read_text())["records"]
    ]


def test_final_cache_is_consumable_by_loader(tmp_path, pilot_parts):
    pytest.importorskip("torch")
    from cv_final_project.synthetic_embedding_data import SyntheticEmbeddingDataset

    source, digest, identity, _ = pilot_parts
    recovery, lead, secondary, _ = _make_parts(tmp_path, pilot_parts)
    final = tmp_path / "final"
    report = parallel.finalize(source, final, [recovery, lead, secondary], digest,
                               identity["source_commit"], identity["boot_id"], identity["gpu_uuid"])
    for split, count in report["split_counts"].items():
        dataset = SyntheticEmbeddingDataset(source, final / "embeddings/manifest.json", split=split)
        assert len(dataset) == count


def test_recover_rejects_a_sealed_wrong_sample(tmp_path, pilot_parts):
    source, digest, _, legacy = pilot_parts
    (legacy / "embeddings/00000001.npz").unlink()
    path = legacy / "embeddings/00000000.npz"
    with np.load(path, allow_pickle=False) as archive:
        payload = dict(archive)
    payload["sample_id"] = np.asarray("wrong")
    np.savez_compressed(path, **payload)
    output = tmp_path / "bad"
    with pytest.raises(ValueError, match="incorrect NPZ sample ID"):
        parallel.recover(source, legacy, output, digest)
    assert not (output / "cache-pilot.json").exists()


def test_recover_drops_terminal_zip_with_missing_members(tmp_path, pilot_parts):
    source, digest, _, legacy = pilot_parts
    path = legacy / "embeddings/00000001.npz"
    np.savez_compressed(path, sample_id=np.asarray("train/000001"))
    report = parallel.recover(source, legacy, tmp_path / "recovered", digest)
    assert report["examples"] == 1
    assert report["ignored_terminal_archive"] == path.name
    evidence = report["ignored_terminal_archive_evidence"]
    assert evidence["sha256"] == parallel._sha256(path)
    assert "missing NPZ members" in evidence["reason"]


def test_recover_drops_terminal_zip_with_invalid_member_crc(tmp_path, pilot_parts):
    source, digest, _, legacy = pilot_parts
    path = legacy / "embeddings/00000001.npz"
    with ZipFile(path, "w") as archive:
        for key in sorted(parallel.ARRAY_KEYS):
            archive.writestr(f"{key}.npy", b"original-member-bytes")
    path.write_bytes(path.read_bytes().replace(b"original-member-bytes", b"damaged--member-bytes", 1))
    report = parallel.recover(source, legacy, tmp_path / "recovered", digest)
    evidence = report["ignored_terminal_archive_evidence"]
    assert report["examples"] == 1 and evidence["name"] == path.name
    assert "invalid ZIP member CRC" in evidence["reason"]
