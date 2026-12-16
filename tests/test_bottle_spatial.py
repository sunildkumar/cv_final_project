import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cv_final_project.bottle_spatial import SpatialClassifier, SpatialForecast, normalize_grids, run_seed


def test_normalization_uses_only_current_training_values():
    current = torch.tensor([
        [[0., 4.], [2., 10.]],
        [[2., 4.], [6., 10.]],
        [[9., 20.], [7., 12.]],
    ], device="cpu")
    future = current.clone() + 2
    mean, scale = normalize_grids(current, future, 2)
    torch.testing.assert_close(mean, torch.tensor([[1., 4.], [4., 10.]], device="cpu"))
    torch.testing.assert_close(scale, torch.tensor([[1., 1.], [2., 1.]], device="cpu"))
    torch.testing.assert_close(current[2], torch.tensor([[8., 16.], [1.5, 2.]], device="cpu"))
    torch.testing.assert_close(future - current, (2 / scale).expand_as(current))


def test_forecast_initially_copies_cells_and_head_uses_spatial_order():
    generator = torch.Generator(device="cpu").manual_seed(9)
    current = torch.randn(2, 16, 8, generator=generator, device="cpu")
    model = SpatialForecast(feature_dim=8).to("cpu").eval()
    torch.testing.assert_close(model.predict(current), current, rtol=0, atol=0)
    with torch.no_grad():
        head = SpatialClassifier(feature_dim=8).to("cpu").eval()
        second = current.roll(1, dims=1)
        logits = head(current, second)
        assert logits.shape == (2, 3)
        assert not torch.allclose(logits, head(current, current))
        assert not torch.allclose(logits, head(current.flip(1), second.flip(1)))


def test_cpu_qualification_updates_models_and_saves_matched_probabilities(tmp_path):
    torch_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        generator = torch.Generator(device="cpu").manual_seed(2026)
        current = torch.randn(9, 16, 1024, generator=generator, device="cpu")
        future = current + 0.5
        truth = torch.arange(9, device="cpu") % 3
        rows = dict(row=np.arange(6, 9), scene=np.array([10, 10, 11]), y=truth[6:].numpy())
        results = run_seed(current, future, truth, 6, rows, tmp_path, 2026, True, lambda _: None)
    finally:
        torch.set_num_threads(torch_threads)
    np.testing.assert_allclose(results["copy_validation_mse"], 0.25, atol=1e-8)
    assert results["predictor"]["final"]["epoch"] == 1
    assert "readout.weight" in results["predictor"]["updated_tensors"]
    assert len({arm["parameters"] for arm in results["arms"].values()}) == 1
    assert all(arm["final"]["epoch"] == 1 for arm in results["arms"].values())
    with np.load(tmp_path / "s2026.npz", allow_pickle=False) as result:
        for key, value in rows.items():
            np.testing.assert_array_equal(result[key], value)
        for arm in ("current", "predicted", "true"):
            assert result[arm].shape == (3, 3)
            np.testing.assert_allclose(result[arm].sum(axis=1), 1, atol=1e-6)
