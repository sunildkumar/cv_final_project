"""Matched forecast readout and frozen checkpoint substitution on CPU."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cv_final_project import bottle_stream_fit as pilot
from cv_final_project.bottle_stream import stream_classification_metrics
from cv_final_project.bottle_stream_transfer import evaluate, load_oracle


@pytest.fixture
def transfer_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "EPOCHS", 1)
    features = np.random.default_rng(2026).normal(size=(9, pilot.FEATURE_DIM)).astype(np.float32)
    arrays = {
        "current": np.arange(8),
        "future": np.array([2, 3, 4, 5, -1, 6, 7, 8]),
        "target": np.array([0, 2, 1, 0, 1, 2, 1, -1]),
        "train": np.array([True, False, True, False, False, True, False, True]),
        "scene": np.array([1, 2, 1, 2, 2, 1, 3, 1]),
        "episode": np.array([1, 2, 1, 2, 2, 1, 3, 1]),
        "end": np.arange(8) + 15,
    }
    pilot_output = tmp_path / "pilot"
    pilot_output.mkdir()
    pilot.fit(features, arrays, pilot_output, lambda _: None)
    rows = np.array([0, 2, 5, 1, 3, 6])
    mean, scale = pilot._normalization(features, arrays["current"][rows[:3]])
    x = pilot._standardize(features, arrays["current"][rows], mean, scale)
    return x, x.roll(2, dims=0), arrays, pilot_output / "D7.pt", mean, scale


def test_forecast_readouts_use_pilot_membership(tmp_path, transfer_inputs):
    x, predicted, arrays, checkpoint, mean, scale = transfer_inputs
    oracle = load_oracle(checkpoint)
    assert not oracle.training
    assert all(p.device.type == "cpu" and not p.requires_grad for p in oracle.parameters())
    weights = torch.load(checkpoint, map_location="cpu")["model_state_dict"]
    paired = torch.cat((x[3:], predicted[3:]), dim=1)
    hidden = torch.nn.functional.gelu(paired @ weights["0.weight"].T + weights["0.bias"])
    expected_logits = hidden @ weights["3.weight"].T + weights["3.bias"]
    torch.testing.assert_close(oracle(x[3:], predicted[3:]), expected_logits)

    events = []
    result = evaluate(x, predicted, arrays, oracle, tmp_path, events.append, mean, scale)
    with np.load(tmp_path / "validation.npz") as saved:
        np.testing.assert_array_equal(saved["row"], [1, 3, 6])
        np.testing.assert_array_equal(saved["scene"], [2, 2, 3])
        np.testing.assert_array_equal(saved["target"], [2, 0, 1])
        np.testing.assert_array_equal(saved["frozen"], expected_logits.argmax(dim=1).numpy())
        for arm in ("fresh", "frozen"):
            metrics = stream_classification_metrics(saved["target"], saved[arm])
            for key, value in metrics.items():
                assert result[arm]["validation"][key] == value

    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["fresh"]["input"] == "predicted_future"
    assert (tmp_path / result["fresh"]["checkpoint"]).is_file()
    assert any("transfer_fresh/epoch" in event for event in events)
    assert any("transfer_frozen/validation_macro_f1" in event for event in events)


def test_evaluate_rejects_incorrect_row_count_and_normalization(tmp_path, transfer_inputs):
    x, predicted, arrays, checkpoint, mean, scale = transfer_inputs
    oracle = load_oracle(checkpoint)
    output = tmp_path / "transfer"
    output.mkdir()
    with pytest.raises(ValueError, match="features of shape"):
        evaluate(x, predicted[:-1], arrays, oracle, output, lambda _: None, mean, scale)
    with pytest.raises(ValueError, match="differs from the frozen D7"):
        evaluate(x, predicted, arrays, oracle, output, lambda _: None, mean + 1, scale)
    assert not list(output.iterdir())
