import hashlib
import json

import numpy as np
import pytest
torch = pytest.importorskip("torch")

from cv_final_project import stream_tune_data as tuning


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def pinned_inputs(tmp_path, monkeypatch):
    pilot, pooled = tmp_path / "pilot", tmp_path / "pooled"
    pilot.mkdir()
    pooled.mkdir()
    scene = np.concatenate(([999], np.repeat(np.random.default_rng(17).permutation(730), 2)))
    train = scene < 700
    current = np.arange(len(scene)) % 4
    target = np.arange(len(scene)) % 3
    target[0] = -1
    labels = pilot / "labels.npz"
    np.savez(
        labels, scene=scene, train=train, current=current, future=current + 4,
        target=target, episode=scene, end=np.arange(len(scene)),
    )
    features = np.arange(8 * 1024, dtype=np.float32).reshape(8, 1024)
    global_path, grid_path = pooled / "global.npy", pooled / "grid.npy"
    np.save(global_path, features)
    grid = np.arange(8 * 16 * 1024, dtype=np.float32).reshape(8, 16 * 1024)
    np.save(grid_path, grid)
    index = pooled / "index.json"
    index.write_text(json.dumps({"representations": {
        "global": {"path": global_path.name, "sha256": _digest(global_path)},
        "4x4": {"path": grid_path.name, "sha256": _digest(grid_path)},
    }}))
    monkeypatch.setattr(tuning, "LABELS_SHA256", _digest(labels))
    monkeypatch.setattr(tuning, "POOLED_INDEX_SHA256", _digest(index))
    monkeypatch.setattr(tuning, "WINDOW_COUNTS", (1400, 60))
    return pilot, pooled, scene, train, current, target, features, grid


def test_load_preserves_pinned_rows_and_scene_split(pinned_inputs):
    pilot, pooled, scene, train, current, target, features, grid = pinned_inputs
    data = tuning.load_data(pilot, pooled, torch.device("cpu"))
    rows = np.concatenate((np.flatnonzero(train), np.flatnonzero(~train & (target >= 0))))
    expected_fit_scenes = np.random.default_rng(2026).permutation(np.arange(700))[:600]
    np.testing.assert_array_equal(data["row"].numpy(), rows)
    np.testing.assert_array_equal(data["scene"].numpy(), scene[rows])
    np.testing.assert_array_equal(data["y"].numpy(), target[rows])
    np.testing.assert_array_equal(data["train"].numpy(), train[rows])
    np.testing.assert_array_equal(data["inner"].numpy(), np.isin(scene[rows], expected_fit_scenes))
    assert len(data["scene"][data["train"] & ~data["inner"]].unique()) == 100
    assert not data["inner"][~data["train"]].any()
    assert all(value.device.type == "cpu" for value in data.values())
    assert data["y"].dtype == data["scene"].dtype == data["row"].dtype == torch.long
    assert data["train"].dtype == data["inner"].dtype == torch.bool
    assert data["x"].dtype == data["future"].dtype == data["grid"].dtype == torch.float32
    np.testing.assert_array_equal(data["x"].numpy(), features[current[rows]])
    np.testing.assert_array_equal(data["future"].numpy(), features[current[rows] + 4])
    np.testing.assert_array_equal(data["grid"].numpy(), grid[current[rows]].reshape(-1, 16, 1024))


def test_load_verifies_only_used_pooled_representations(pinned_inputs):
    pilot, pooled, *_ = pinned_inputs
    (pooled / "grid.npy").write_bytes(b"tampered")
    assert tuning.load_data(pilot, pooled, torch.device("cpu"), spatial=False)["grid"] is None
    with pytest.raises(ValueError, match=r"unexpected SHA-256 for .*grid\.npy"):
        tuning.load_data(pilot, pooled, torch.device("cpu"))
    (pooled / "global.npy").write_bytes(b"tampered")
    with pytest.raises(ValueError, match=r"unexpected SHA-256 for .*global\.npy"):
        tuning.load_data(pilot, pooled, torch.device("cpu"), spatial=False)


def test_standardize_uses_masked_current_and_position_specific_stats(monkeypatch):
    monkeypatch.setattr(tuning, "BATCH_ROWS", 1)
    device = torch.device("cpu")
    x = torch.tensor([[1., 4.], [3., 4.], [200., 100.], [300., 200.]], device=device)
    future = x + 10
    grid = torch.stack((x, x * 2 + 10), dim=1)
    data = {
        "x": x,
        "future": future,
        "grid": grid,
        "inner": torch.tensor([True, True, False, False], device=device),
        "train": torch.tensor([True, True, True, False], device=device),
    }
    result = tuning.standardize(data, data["inner"])
    torch.testing.assert_close(result["mean"], torch.tensor([2., 4.], device=device))
    torch.testing.assert_close(result["scale"], torch.ones(2, device=device))
    torch.testing.assert_close(result["x"], x - result["mean"])
    torch.testing.assert_close(result["future"], future - result["mean"])
    torch.testing.assert_close(result["grid_mean"], torch.tensor([[2., 4.], [14., 18.]], device=device))
    torch.testing.assert_close(result["grid_scale"], torch.tensor([[1., 1.], [2., 1.]], device=device))
    torch.testing.assert_close(result["grid"], (grid - result["grid_mean"]) / result["grid_scale"])
    assert result["train"] is data["train"]
    torch.testing.assert_close(x, torch.tensor([[1., 4.], [3., 4.], [200., 100.], [300., 200.]], device=device))
    refit = tuning.standardize(dict(data, grid=None), data["train"])
    torch.testing.assert_close(refit["mean"], x[:3].mean(dim=0))
    assert refit["grid"] is refit["grid_mean"] is refit["grid_scale"] is None
    with pytest.raises(ValueError, match="outer validation"):
        tuning.standardize(data, ~data["inner"])
    with pytest.raises(ValueError, match="mask is empty"):
        tuning.standardize(data, data["inner"] & ~data["inner"])
