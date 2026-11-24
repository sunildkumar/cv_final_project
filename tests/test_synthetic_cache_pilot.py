import hashlib
import json

import numpy as np
import pytest

from cv_final_project import synthetic_cache_pilot as pilot
from cv_final_project.synthetic_video import export_paired_videos, paired_motion_config


class _FakeEncoder:
    frames_per_clip = 64
    device = "cpu"
    model_id = pilot.MODEL_ID
    revision = pilot.MODEL_REVISION

    def encode(self, clips):
        values = clips.mean(axis=(1, 2, 3, 4), dtype=np.float32)
        return np.repeat(values[:, None], 1024, axis=1)


@pytest.fixture
def tiny_pilot(tmp_path, monkeypatch):
    sizes = {"train": 3, "validation": 1, "test": 1}
    monkeypatch.setattr(pilot, "PILOT_SPLITS", sizes)
    monkeypatch.setattr(pilot, "BENCHMARK_COUNT", 2)
    config = paired_motion_config({"splits": [
        {"name": name, "size": size, "speed_min": 1.0, "speed_max": 2.0}
        for name, size in sizes.items()
    ]})
    video_dir = tmp_path / "videos"
    export_paired_videos(config, video_dir)
    identity = dict.fromkeys((
        "host", "boot_id", "gpu_uuid", "nvidia_driver", "encoder_lock_sha256",
        "uv", "python", "python_executable", "torch", "torchvision", "transformers", "cuda_runtime",
        "source_commit",
    ), "fixture")
    qualification = tmp_path / "qualification.json"
    qualification.write_text(json.dumps({**identity, "model_revision": pilot.MODEL_REVISION,
                                         "examples": dict.fromkeys(sizes, 1)}))
    return video_dir / "manifest.json", qualification, identity


def test_warm_benchmark_and_full_use_the_same_immutable_source(tmp_path, tiny_pilot):
    source, qualification, identity = tiny_pilot
    original_source = source.read_bytes()
    benchmark_dir, full_dir = tmp_path / "benchmark", tmp_path / "full"
    benchmark_dir.mkdir()
    full_dir.mkdir()
    benchmark = pilot.run_pilot_cache(
        "benchmark", source, benchmark_dir, qualification, identity, _FakeEncoder,
    )
    assert benchmark["status"] == "complete"
    assert benchmark["examples"] == 2 and benchmark["warmup_examples"] == 1
    assert 0 < benchmark["record_processing_seconds"] < benchmark["elapsed_seconds_including_model_load"]
    assert benchmark["estimated_full_record_seconds"] == pytest.approx(
        5 * benchmark["record_processing_seconds"] / 2
    )
    warm = json.loads((benchmark_dir / "warmup/manifest.json").read_text())
    timed = json.loads((benchmark_dir / "embeddings/manifest.json").read_text())
    assert warm["partial_benchmark"]["offset"] == 0
    assert timed["partial_benchmark"]["offset"] == 1
    assert [row["sample_id"] for row in warm["records"]] == ["train/000000"]
    assert [row["sample_id"] for row in timed["records"]] == ["train/000001", "train/000002"]

    full = pilot.run_pilot_cache(
        "full", source, full_dir, qualification, identity, _FakeEncoder,
        benchmark=benchmark_dir / "cache-pilot.json",
    )
    cache = json.loads((full_dir / "embeddings/manifest.json").read_text())
    assert full["status"] == "complete"
    assert full["split_counts"] == {"train": 3, "validation": 1, "test": 1}
    assert "partial_benchmark" not in cache
    assert source.read_bytes() == original_source
    assert cache["source_manifest_sha256"] == hashlib.sha256(original_source).hexdigest()
    assert cache["source_manifest_sha256"] == timed["source_manifest_sha256"]
    assert [row["sample_id"] for row in cache["records"]] == [
        row["sample_id"] for row in json.loads(original_source)["records"]
    ]


def test_full_rejects_benchmark_on_different_checkout_before_loading_model(tmp_path, tiny_pilot):
    source, qualification, identity = tiny_pilot
    benchmark_dir, full_dir = tmp_path / "benchmark", tmp_path / "full"
    benchmark_dir.mkdir()
    full_dir.mkdir()
    pilot.run_pilot_cache("benchmark", source, benchmark_dir, qualification, identity, _FakeEncoder)

    with pytest.raises(ValueError, match="benchmark source_commit"):
        pilot.run_pilot_cache(
            "full", source, full_dir, qualification, {**identity, "source_commit": "different"},
            lambda: pytest.fail("model must not load before evidence is validated"),
            benchmark=benchmark_dir / "cache-pilot.json",
        )
    report = json.loads((full_dir / "cache-pilot.json").read_text())
    assert report["status"] == "failed" and report["error_type"] == "ValueError"
    assert report["source_manifest_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert not (full_dir / "embeddings").exists()


def test_output_cannot_mutate_source_dataset(tiny_pilot):
    source, qualification, identity = tiny_pilot
    output = source.parent / "cache"
    output.mkdir()
    with pytest.raises(ValueError, match="output must be outside"):
        pilot.run_pilot_cache("benchmark", source, output, qualification, identity, _FakeEncoder)
    assert not list(output.iterdir())
