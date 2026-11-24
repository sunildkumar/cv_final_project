import hashlib
import json
from pathlib import Path
import subprocess

import av
import numpy as np
import pytest

from cv_final_project.generate_motion import main
from cv_final_project.synthetic import MotionDataset, positions_at, render_frames
from cv_final_project import synthetic_video
from cv_final_project.synthetic_video import export_paired_videos, paired_motion_config


@pytest.fixture
def tiny_overrides():
    return {
        "width": 48,
        "height": 44,
        "splits": [
            {"name": "train", "size": 1, "speed_min": 1.0, "speed_max": 1.0},
            {"name": "test", "size": 1, "speed_min": 1.0, "speed_max": 1.0},
        ],
    }


def _decode(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        frames = list(container.decode(stream))
        return (
            stream.average_rate,
            np.array([f.time for f in frames]),
            np.stack([f.to_ndarray(format="gray") for f in frames]),
        )


def test_cli_round_trips_paired_videos_and_exact_targets(tmp_path, tiny_overrides):
    config_path = tmp_path / "fixture.json"
    config_path.write_text(json.dumps(tiny_overrides))
    first, second = tmp_path / "first", tmp_path / "second"
    assert main(["--format", "paired-video", "--config", str(config_path),
                 "--output", str(first)]) == 0
    config = paired_motion_config(tiny_overrides)
    export_paired_videos(config, second)

    manifests = [json.loads((root / "manifest.json").read_text()) for root in (first, second)]
    assert all(manifest["schema_version"] == 1 for manifest in manifests)
    records, repeats = (manifest["records"] for manifest in manifests)
    assert [record["sample_id"] for record in records] == ["train/000000", "test/000000"]
    assert len(records) == len(repeats) == 2
    assert len({record["trajectory_id"] for record in records}) == 2

    for record, repeat in zip(records, repeats, strict=True):
        assert record["trajectory_id"] == repeat["trajectory_id"]
        assert record["sample_id"] == repeat["sample_id"]
        assert record["target_xy"] == repeat["target_xy"]
        assert record["observed_clip_ranges"] == [[0, 63], [9, 72]]
        assert (record["cutoff_frame"], record["target_frame"]) == (72, 99)

        sample = MotionDataset(config, record["split"])[0]
        positions = positions_at(
            np.arange(137) / 9, sample.initial_position,
            sample.initial_velocity, sample.acceleration,
        )
        np.testing.assert_allclose(record["target_xy"], positions[99], rtol=0, atol=1e-12)
        assert np.all(positions >= sample.radius)
        assert np.all(positions <= [config.width - 1 - sample.radius,
                                    config.height - 1 - sample.radius])
        expected = render_frames(positions, config, sample.radius, sample.shape)[:, 0]
        for name, offset, count in (("observed", 0, 73), ("future", 73, 64)):
            entry = record[name]
            assert entry["path"] == f"{record['split']}/{name}/000000.mkv"
            assert (entry["frame_offset"], entry["frame_count"]) == (offset, count)
            assert (entry["width"], entry["height"]) == (config.width, config.height)
            assert entry["local_frame_range"] == [0, count - 1]
            path = first / entry["path"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
            fps, times, frames = _decode(path)
            assert fps == entry["fps"] == 9
            # Matroska timestamps have millisecond granularity.
            np.testing.assert_allclose(times, np.arange(count) / 9, rtol=0, atol=0.001)
            np.testing.assert_array_equal(frames, expected[offset:offset + count])
            np.testing.assert_array_equal(frames, _decode(second / repeat[name]["path"])[2])

    with pytest.raises(FileExistsError):
        export_paired_videos(config, first)


def test_cross_split_copy_fails_before_manifest_publish(tmp_path, tiny_overrides, monkeypatch):
    from dataclasses import replace

    config = paired_motion_config(tiny_overrides)
    trajectory = MotionDataset(config, "train")[0]
    monkeypatch.setattr(MotionDataset, "__iter__", lambda dataset: iter([
        replace(trajectory, sample_id=f"{dataset.split.name}/000000"),
    ]))
    output = tmp_path / "duplicate"
    with pytest.raises(ValueError, match="duplicate trajectory: test/000000"):
        export_paired_videos(config, output)
    assert not (output / "manifest.json").exists()


def test_pilot_profile_has_exact_splits_and_keeps_legacy_export(tmp_path, tiny_overrides):
    path = Path(__file__).resolve().parents[1] / "configs/motion-acceleration-pilot.json"
    config = paired_motion_config(json.loads(path.read_text()))
    assert (config.width, config.height) == (80, 80)
    assert (config.acceleration_min, config.acceleration_max) == (0.05, 0.15)
    assert [(split.name, split.size, split.speed_min, split.speed_max) for split in config.splits] == [
        ("train", 5000, 1.0, 2.0), ("validation", 2500, 1.0, 2.0), ("test", 2500, 1.0, 2.0),
    ]
    with pytest.raises(ValueError, match="requires dt"):
        paired_motion_config({"dt": 1.0})

    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(json.dumps(tiny_overrides))
    output = tmp_path / "legacy"
    assert main(["--config", str(legacy_path), "--output", str(output)]) == 0
    assert (output / "train/000000.npz").is_file()
    assert (output / "preview-train.png").is_file()
    assert not (output / "train/observed").exists()


def test_cli_requires_paired_video_config_before_writing(tmp_path, capsys):
    output = tmp_path / "missing-config"
    with pytest.raises(SystemExit) as error:
        main(["--format", "paired-video", "--output", str(output)])
    assert error.value.code == 2
    assert "paired-video requires an explicit --config" in capsys.readouterr().err
    assert not output.exists()


def test_provenance_comes_from_source_checkout(tmp_path, monkeypatch):
    checkout = Path(synthetic_video.__file__).resolve().parents[2]
    command = ["git", "-C", str(checkout), "rev-parse", "HEAD"]
    revision = subprocess.check_output(command, text=True).strip()
    monkeypatch.chdir(tmp_path)
    assert synthetic_video._environment()["git_revision"] == revision

    # A wheel can run inside a different Git worktree. Its installed location
    # cannot identify the source checkout, even if the caller's cwd is in Git.
    monkeypatch.chdir(checkout)
    installed = tmp_path / "site-packages/cv_final_project/synthetic_video.py"
    monkeypatch.setattr(synthetic_video, "__file__", str(installed))
    environment = synthetic_video._environment()
    assert environment["git_revision"] is None
    assert environment["git_dirty"] is None
