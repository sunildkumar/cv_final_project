"""Tiny deterministic CPU-only checks; no training or downloaded artifacts."""
from dataclasses import replace
import json

import numpy as np
import pytest

from cv_final_project.generate_motion import export_dataset, main
from cv_final_project.motion_baselines import image_centroids, polynomial_forecast, run_baselines
from cv_final_project.synthetic import (
    MotionConfig, MotionDataset, SplitConfig, _extent,
    load_sample, positions_at, render_frames,
)


def tiny(**kwargs):
    defaults = dict(width=32, height=28, context_frames=4, horizons=(1, 3),
                    radius_min=2, radius_max=3,
                    splits=(SplitConfig("train", 8, 0.5, 1), SplitConfig("test", 5, 1.5, 2)))
    return MotionConfig(**(defaults | kwargs))


@pytest.mark.parametrize("acceleration", [0.0, 0.1])
def test_exact_future_labels_and_units(acceleration):
    c = tiny(dt=0.5, acceleration_min=acceleration, acceleration_max=acceleration)
    sample = MotionDataset(c)[0]
    observed_times = np.arange(c.context_frames) * c.dt
    target_times = (c.context_frames - 1 + np.array(c.horizons)) * c.dt
    expected = lambda t: (sample.initial_position + t[:, None] * sample.initial_velocity
                          + 0.5 * t[:, None]**2 * sample.acceleration)
    np.testing.assert_allclose(sample.observed_positions, expected(observed_times))
    np.testing.assert_allclose(sample.target_positions, expected(target_times))
    assert target_times[0] > observed_times[-1]
    assert sample.frames.shape == (4, 1, 28, 32)
    assert sample.frames.dtype == np.uint8
    inputs, labels = sample.model_arrays(c)
    assert inputs.dtype == labels.dtype == np.float32
    assert inputs.min() >= 0 and inputs.max() <= 1
    np.testing.assert_allclose(labels, sample.target_positions / [31, 27], rtol=1e-6)


def test_reproducibility_and_split_independence():
    c = tiny()
    dataset = MotionDataset(c)
    expected = dataset[3]
    dataset[1]
    actual = MotionDataset(c)[3]
    np.testing.assert_array_equal(expected.frames, actual.frames)
    np.testing.assert_array_equal(expected.target_positions, actual.target_positions)
    # Resizing/reordering another split cannot perturb training samples.
    altered = replace(c, splits=(replace(c.splits[1], size=10), c.splits[0]))
    np.testing.assert_array_equal(expected.frames, MotionDataset(altered)[3].frames)
    assert not np.array_equal(expected.initial_position, MotionDataset(c, "test")[3].initial_position)
    assert not np.array_equal(expected.initial_position, MotionDataset(replace(c, seed=27))[3].initial_position)


def test_speed_holdouts():
    c = MotionConfig()
    bounds = (1, 2)
    for split in c.splits:
        for sample in MotionDataset(replace(c, splits=(replace(split, size=5),)), split.name):
            speed = np.linalg.norm(sample.initial_velocity)
            assert split.speed_min - 1e-12 <= speed <= split.speed_max + 1e-12
            if split.name.endswith("slow"):
                assert speed < bounds[0]
            elif split.name.endswith("fast"):
                assert speed > bounds[1]


def test_visibility_through_continuous_trajectory():
    c = tiny(acceleration_min=0.05, acceleration_max=0.2)
    for sample in MotionDataset(c):
        times = np.linspace(0, (c.context_frames - 1 + max(c.horizons)) * c.dt, 301)
        positions = positions_at(times, sample.initial_position, sample.initial_velocity, sample.acceleration)
        assert np.all(positions >= sample.radius)
        assert np.all(positions <= np.array([c.width - 1, c.height - 1]) - sample.radius)
        assert np.all(sample.frames.sum(axis=(1, 2, 3)) > 0)


def test_extent_handles_turn_between_frames():
    lower, upper = _extent(np.array([2., -2.]), np.array([-2., 2.]), 2.)
    np.testing.assert_allclose(lower, [0, -1])
    np.testing.assert_allclose(upper, [1, 0])


@pytest.mark.parametrize("shape", ["circle", "square"])
def test_subpixel_render_and_centroids(shape):
    c = tiny(shapes=(shape,), supersample=8)
    positions = np.array([[10.0, 12.0], [10.5, 12.25]])
    frames = render_frames(positions, c, 3, shape)
    assert not np.array_equal(frames[0], frames[1])
    assert np.any((frames > 0) & (frames < 255))
    np.testing.assert_allclose(image_centroids(frames), positions, atol=0.08)
    # Square has more foreground area for the same half-side/radius.
    other = render_frames(positions, c, 3, "circle" if shape == "square" else "square")
    assert (frames.sum() > other.sum()) == (shape == "square")


@pytest.mark.parametrize("kwargs", [
    {"dt": 0}, {"dt": float("nan")}, {"seed": -1}, {"width": 2},
    {"context_frames": 1}, {"context_frames": 3.5}, {"supersample": 0},
    {"horizons": ()}, {"horizons": (0,)}, {"horizons": (2, 1)},
    {"horizons": (1, 1)}, {"shapes": ("triangle",)}, {"shapes": ()},
    {"radius_min": 0.1}, {"radius_max": float("inf")},
    {"acceleration_min": -1}, {"acceleration_max": 10},
    {"splits": ()}, {"splits": (SplitConfig("train", 2, 1, 2),) * 2},
])
def test_bad_configs_fail_early(kwargs):
    with pytest.raises(ValueError):
        tiny(**kwargs)


@pytest.mark.parametrize("args", [("../oops", 1, 0, 1), ("train", 0, 0, 1),
                                   ("train", 1, -1, 1), ("train", 1, 2, 1),
                                   ("train", 1, 0, float("inf"))])
def test_bad_splits(args):
    with pytest.raises(ValueError):
        SplitConfig(*args)


def test_unknown_split_and_indices():
    with pytest.raises(ValueError):
        MotionDataset(tiny(), "missing")
    ds = MotionDataset(tiny())
    for index in (-1, len(ds), 0.5):
        with pytest.raises(IndexError):
            ds[index]


def test_manifest_export_roundtrip_and_no_overwrite(tmp_path):
    c = tiny(splits=(SplitConfig("train", 2, 0.5, 1),))
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(c.to_dict()))
    assert MotionConfig.from_json(config_path) == c
    output = tmp_path / "motion"
    manifest = export_dataset(c, output)
    assert manifest["environment"]["device"] == "CPU"
    assert len(list((output / "train").glob("*.npz"))) == 2
    sample = load_sample(output / "train" / "000001.npz")
    original = MotionDataset(c)[1]
    np.testing.assert_array_equal(sample.frames, original.frames)
    np.testing.assert_array_equal(sample.target_positions, original.target_positions)
    assert sample.sample_id == original.sample_id
    assert sample.shape == original.shape
    assert sample.radius == original.radius
    assert (output / "preview-train.png").is_file()
    with pytest.raises(FileExistsError):
        export_dataset(c, output)


def test_cli_and_report(tmp_path):
    c = tiny(splits=(SplitConfig("train", 8, 0.5, 1), SplitConfig("test", 3, 1.5, 2)))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(c.to_dict()))
    assert main(["--config", str(path), "--output", str(tmp_path / "result"), "--baselines"]) == 0
    report = json.loads((tmp_path / "result" / "baseline_metrics.json").read_text())
    assert report["fit_split"] == "train"
    assert set(report["metrics"]) == {"train", "test"}
    for name in ("constant_velocity", "linear_fit"):
        errors = report["metrics"]["test"]["baselines"][name]["mean_euclidean_error"]
        assert len(errors) == len(c.horizons)
        assert max(errors) < 0.5
    with pytest.raises(SystemExit) as exc:
        main(["--config", str(path), "--output", str(tmp_path / "result")])
    assert exc.value.code == 2


def test_forecast_reproduces_quadratic_and_velocity_failure():
    c = tiny(acceleration_max=0.1)
    times = np.arange(c.context_frames) * c.dt
    centers = positions_at(times, np.array([10., 10.]), np.array([0.5, 0.]), np.array([0.1, -0.1]))
    targets = positions_at((c.context_frames - 1 + np.array(c.horizons)) * c.dt,
                           np.array([10., 10.]), np.array([0.5, 0.]), np.array([0.1, -0.1]))
    np.testing.assert_allclose(polynomial_forecast(centers, c, 2), targets, atol=1e-12)
    assert np.linalg.norm(polynomial_forecast(centers, c, 1) - targets) > 0.5
    with pytest.raises(ValueError):
        image_centroids(np.zeros((3, 1, 4, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        polynomial_forecast(centers[:2], c, 2)


def test_baseline_does_not_use_observed_ground_truth(monkeypatch):
    # Poison privileged observed positions; raster-derived baselines must be unchanged.
    c = tiny(splits=(SplitConfig("train", 5, 0.5, 1),))
    expected = run_baselines(c)
    original = MotionDataset.__getitem__
    def poisoned(self, index):
        return replace(original(self, index), observed_positions=np.full((4, 2), np.nan))
    monkeypatch.setattr(MotionDataset, "__getitem__", poisoned)
    assert run_baselines(c) == expected
