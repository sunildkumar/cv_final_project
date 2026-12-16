import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cv_final_project.bottle_horizons import static_config
from cv_final_project.bottle_weighted import (
    ARMS, CONTROLS, WeightedPredictor, bootstrap, feature_weights, fit_weighted,
)
from tests.test_bottle_horizons import _membership


def test_coordinate_weights_use_only_centered_future_columns():
    coefficients = torch.tensor([
        [3., 2., 1., 1., 2., 3.],
        [6., 1., 0., 1., 0., 0.],
        [7., 4., 1., 1., 1., -3.],
    ], device="cpu")
    result = feature_weights(coefficients, seed=2026)
    expected = torch.tensor([0., .75, 2.25], device="cpu")
    torch.testing.assert_close(result["weighted"], expected)
    torch.testing.assert_close(result["shuffled"], expected[result["permutation"]])
    torch.testing.assert_close(result["weighted"].mean(), torch.ones((), device="cpu"))
    coefficients[:, :3] += torch.arange(3, device="cpu").unsqueeze(1) * 10
    coefficients[:, 3:] += torch.tensor([0., 11., -3.], device="cpu")
    torch.testing.assert_close(feature_weights(coefficients, 2026)["weighted"], expected)
    with pytest.raises(ValueError, match="positive mean"):
        feature_weights(torch.ones_like(coefficients), 2026)


def test_matched_predictors_share_initialization_and_change_only_objective():
    config = static_config(40, 2026)["profiles"]["predictor"]["cfg"]
    model1 = WeightedPredictor(config, torch.ones(1024, device="cpu")).eval()
    model2 = WeightedPredictor(config, torch.linspace(0, 2, 1024, device="cpu")).eval()
    x = torch.zeros((2, 1024), device="cpu")
    target = torch.zeros_like(x)
    target[:, -1] = 2
    for first, second in zip(model1.parameters(), model2.parameters(), strict=True):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    torch.testing.assert_close(model1.loss(x, target), torch.nn.functional.mse_loss(x, target))
    torch.testing.assert_close(model2.loss(x, target), 2 * model1.loss(x, target))


def test_synthetic_weighted_fit_writes_probability_artifacts_and_bootstraps(tmp_path):
    generator = torch.Generator(device="cpu").manual_seed(2026)
    membership = _membership()
    x = torch.randn((12, 1024), generator=generator, device="cpu")
    raw = {
        "x": x, "future": x.roll(1, dims=1), "grid": None,
        "train": torch.tensor([True] * 6 + [False] * 6, device="cpu"),
        "y": torch.tensor([0, 1, 2] * 2 + membership["target"].tolist(), device="cpu"),
    }
    config = static_config(40, 2026)
    for profile in config["profiles"].values():
        profile["epoch"] = 1
        profile["cfg"]["width"] = 4
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        logs = []
        results = fit_weighted(raw, config, membership, tmp_path, logs.append)
    finally:
        torch.set_num_threads(threads)
    assert set(results) == set(ARMS)
    with np.load(tmp_path / "validation.npz") as data:
        np.testing.assert_array_equal(data["row"], membership["row"])
        predictions = {arm: {2026: data[arm].argmax(axis=1)} for arm in ARMS}
        for arm in ARMS:
            np.testing.assert_allclose(data[arm].sum(axis=1), 1.0, atol=1e-6)
    assert len(logs) == 10
    for arm in CONTROLS:
        assert any(f"{arm}-predictor/val_mse" in log for log in logs)
        assert any(f"{arm}-head/val_macro_f1" in log for log in logs)
    assert any("linear_oracle/val_loss" in log for log in logs)
    report = bootstrap(membership["target"], membership["scene"], predictions, draws=16)
    assert report["scenes"] == 2
    assert set(report["paired_macro_f1"]) == {"weighted_minus_uniform", "weighted_minus_shuffled"}
    assert report["paired_macro_f1"]["weighted_minus_uniform"]["defined_draws"] == 16
