"""Verify CPU training seeds for the forecast and transfer fits."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cv_final_project import bottle_stream_fit as pilot
from cv_final_project import bottle_stream_forecast_fit as forecast
from cv_final_project import bottle_stream_transfer as transfer


class StochasticPredictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.zeros((), device="cpu"))
        self.rows = []
        self.noise = []

    def predict(self, x, *, grid):
        return x + self.offset

    def loss(self, x, future, *, grid, oracle):
        self.rows.extend(x[:, 0].tolist())
        noise = torch.randn_like(x)
        self.noise.extend(noise.flatten().tolist())
        return (self.predict(x, grid=grid) + noise - future).square().mean(), {}


def test_forecast_seed_controls_training_shuffle_and_sampling(tmp_path, monkeypatch):
    monkeypatch.setattr(forecast, "EPOCHS", 1)
    monkeypatch.setattr(forecast, "BATCH_SIZE", 2)
    x = torch.arange(24, dtype=torch.float32, device="cpu").reshape(8, 3)

    def run(name, **seed):
        output = tmp_path / name
        output.mkdir()
        model = StochasticPredictor()
        ambient_rng = torch.random.get_rng_state()
        predictions, _ = forecast.fit_predictor(
            model, x, x + 1, None, 6, None, output, lambda _: None, **seed,
        )
        assert torch.equal(torch.random.get_rng_state(), ambient_rng)
        return model.rows, model.noise, predictions

    default_rows, default_noise, default_predictions = run("default")
    rows, noise, predictions = run("explicit-default", seed=2026)
    assert rows == default_rows
    assert noise == default_noise
    assert torch.equal(predictions, default_predictions)

    rows, noise, predictions = run("different", seed=2027)
    assert rows != default_rows
    assert noise != default_noise
    assert not torch.equal(predictions, default_predictions)
    repeated_rows, repeated_noise, repeated_predictions = run("repeated", seed=2027)
    assert repeated_rows == rows
    assert repeated_noise == noise
    assert torch.equal(repeated_predictions, predictions)


def test_transfer_seed_controls_fresh_classifier(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "EPOCHS", 1)
    monkeypatch.setattr(pilot, "BATCH_SIZE", 3)
    generator = torch.Generator(device="cpu").manual_seed(51)
    x = torch.randn(9, pilot.FEATURE_DIM, generator=generator, device="cpu")
    predicted = x.roll(1, dims=0)
    arrays = {
        "current": np.arange(9),
        "future": np.arange(9),
        "target": np.tile(np.arange(3), 3),
        "train": np.arange(9) < 6,
        "scene": np.repeat([0, 1], [6, 3]),
        "episode": np.repeat([0, 1], [6, 3]),
        "end": np.arange(9),
    }
    mean = np.zeros(pilot.FEATURE_DIM, dtype=np.float32)
    scale = np.ones(pilot.FEATURE_DIM, dtype=np.float32)

    def oracle(current, future):
        return current[:, :pilot.CLASSES] + future[:, :pilot.CLASSES]

    def run(name, **seed):
        output = tmp_path / name
        output.mkdir()
        ambient_rng = torch.random.get_rng_state()
        result = transfer.evaluate(
            x, predicted, arrays, oracle, output, lambda _: None, mean, scale, **seed,
        )
        assert torch.equal(torch.random.get_rng_state(), ambient_rng)
        checkpoint = torch.load(output / result["fresh"]["checkpoint"], map_location="cpu")
        epochs = (output / result["epochs_file"]).read_text()
        return result["frozen"], checkpoint["model_state_dict"], epochs

    frozen, state, epochs = run("default")
    explicit_frozen, explicit_state, explicit_epochs = run("explicit-default", seed=2026)
    assert explicit_frozen == frozen
    assert explicit_epochs == epochs
    assert all(torch.equal(state[key], explicit_state[key]) for key in state)

    different_frozen, different_state, different_epochs = run("different", seed=2027)
    assert different_frozen == frozen
    assert different_epochs != epochs
    assert not torch.equal(state["0.weight"], different_state["0.weight"])
    _, repeated_state, repeated_epochs = run("repeated", seed=2027)
    assert repeated_epochs == different_epochs
    assert all(torch.equal(different_state[key], repeated_state[key]) for key in state)
