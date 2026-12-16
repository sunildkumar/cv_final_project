"""Check feature predictor selection, logging, and row order on CPU."""

import json

import pytest

torch = pytest.importorskip("torch")

from cv_final_project import bottle_stream_forecast_fit as forecast_fit


class GridPredictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.zeros((), device="cpu"))

    def predict(self, x, *, grid):
        assert grid.dtype == torch.float32
        return x + grid[:, 0, :1] + self.offset

    def loss(self, x, future, *, grid, oracle):
        prediction = self.predict(x, grid=grid)
        oracle(x, future)
        mse = (prediction - future).square().mean()
        return mse, {"mse": mse.detach()}


@pytest.mark.parametrize("train_offset", [0.0, 2.0])
def test_fit_restores_earliest_validation_minimum(tmp_path, monkeypatch, train_offset):
    monkeypatch.setattr(forecast_fit, "EPOCHS", 3)
    monkeypatch.setattr(forecast_fit, "BATCH_SIZE", 2)
    x = torch.arange(18, dtype=torch.float32, device="cpu").reshape(6, 3)
    grid = torch.arange(1, 7, dtype=torch.float16, device="cpu").reshape(6, 1, 1)
    future = x + grid[:, 0, :1]
    future[:3] += train_offset
    model = GridPredictor()
    logged = []
    oracle_rows = []

    def oracle(current, target):
        oracle_rows.extend(current[:, 0].tolist())
        assert len(current) == len(target)

    predictions, result = forecast_fit.fit_predictor(model, x, future, grid, 3, oracle, tmp_path, logged.append)

    epochs = [json.loads(line) for line in (tmp_path / result["epochs_file"]).read_text().splitlines()]
    assert logged == epochs
    assert [row["epoch"] for row in epochs] == [1, 2, 3]
    assert epochs[0]["train_loss"] == epochs[0]["train_mse"]
    assert sorted(oracle_rows) == sorted([0, 3, 6] * 3)
    assert result["best_epoch"] == 1
    losses = [row["validation_mse"] for row in epochs]
    if train_offset:
        assert losses[0] < losses[-1]
    else:
        assert losses == [0.0, 0.0, 0.0]
    checkpoint = torch.load(tmp_path / result["checkpoint"], map_location="cpu")
    assert checkpoint["epoch"] == 1
    assert not predictions.requires_grad
    torch.testing.assert_close(predictions, x + grid[:, 0, :1] + checkpoint["model_state_dict"]["offset"])
    assert result["validation_mse"] == pytest.approx((predictions[3:] - future[3:]).square().mean().item())
    assert result["copy_mse"] == pytest.approx((x[3:] - future[3:]).square().mean().item())
    assert result["train_mse"] == pytest.approx((predictions[:3] - future[:3]).square().mean().item())
