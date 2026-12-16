"""Initialization, joint fit, and checkpoint selection for the direct spatial arm."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cv_final_project import bottle_stream_direct, bottle_stream_fit as pilot
from cv_final_project.bottle_stream_predictors import GRID_SIZE, SpatialTransformer


def test_direct_initialization_matches_forecast_transformer_and_classifier():
    seed = 771
    with torch.random.fork_rng(devices=[]):
        direct = bottle_stream_direct._DirectClassifier(seed)
        head_rng_state = torch.get_rng_state()
        torch.random.default_generator.manual_seed(seed)
        transformer = SpatialTransformer()
        torch.random.default_generator.manual_seed(seed)
        head = torch.nn.Sequential(
            torch.nn.Linear(2 * pilot.FEATURE_DIM, pilot.HIDDEN_DIM, device="cpu"),
            torch.nn.GELU(),
            torch.nn.Dropout(pilot.DROPOUT),
            torch.nn.Linear(pilot.HIDDEN_DIM, pilot.CLASSES, device="cpu"),
        )
        torch.testing.assert_close(torch.get_rng_state(), head_rng_state)

    for actual, expected in ((direct.transformer, transformer), (direct.head, head)):
        for name, parameter in expected.state_dict().items():
            torch.testing.assert_close(actual.state_dict()[name], parameter, rtol=0, atol=0)
    current = torch.ones(2, pilot.FEATURE_DIM, device="cpu")
    grid = torch.zeros(2, GRID_SIZE, pilot.FEATURE_DIM, device="cpu", dtype=torch.float16)
    with torch.no_grad():
        expected = head.eval()(torch.cat((current, current), dim=1))
        actual = direct.eval()(current, grid)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_direct_fit_updates_both_components_and_selects_earliest_best_epoch(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "EPOCHS", 3)
    scores = iter((0.2, 0.4, 0.4, 0.5))
    original_metrics = bottle_stream_direct.stream_classification_metrics

    def metrics(targets, predictions):
        return {**original_metrics(targets, predictions), "macro_f1": next(scores)}

    monkeypatch.setattr(bottle_stream_direct, "stream_classification_metrics", metrics)
    seed = 2026
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(7, pilot.FEATURE_DIM, generator=generator, device="cpu")
    grid = torch.randn(7, GRID_SIZE, pilot.FEATURE_DIM, generator=generator, device="cpu").half()
    targets = torch.tensor([0, 1, 2, 2, 0, 1, 2], device="cpu")
    events = []
    rng_state = torch.get_rng_state()
    result, probabilities = bottle_stream_direct.fit_direct(
        x, grid, targets, 4, seed, tmp_path, events.append,
    )
    torch.testing.assert_close(torch.get_rng_state(), rng_state)

    records = [json.loads(line) for line in (tmp_path / result["epochs_file"]).read_text().splitlines()]
    assert [record["epoch"] for record in records] == [1, 2, 3]
    assert [event["direct/validation_macro_f1"] for event in events] == [0.2, 0.4, 0.4]
    assert result["best_epoch"] == 2
    assert result["validation"] == records[1]["validation"]

    checkpoint = torch.load(tmp_path / result["checkpoint"], map_location="cpu", weights_only=True)
    assert checkpoint["epoch"] == 2
    assert checkpoint["seed"] == seed
    with torch.random.fork_rng(devices=[]):
        model = bottle_stream_direct._DirectClassifier(seed)
    for parameter in ("transformer.readout.weight", "head.0.weight"):
        assert not torch.equal(model.state_dict()[parameter], checkpoint["model_state_dict"][parameter])
    # Discount AdamW decay to verify that gradients reach the token projection.
    decay = 1 - pilot.LEARNING_RATE * pilot.WEIGHT_DECAY
    decay_only = model.transformer.projection.weight.detach() * decay * decay
    assert not torch.allclose(checkpoint["model_state_dict"]["transformer.projection.weight"], decay_only)
    model.load_state_dict(checkpoint["model_state_dict"])
    with torch.no_grad():
        logits = model.eval()(x[4:], grid[4:])
        expected = logits.softmax(dim=1).numpy()
        loss = torch.nn.functional.cross_entropy(
            logits, targets[4:], weight=torch.tensor([4 / 3, 4 / 3, 2 / 3], device="cpu"),
        )
    assert probabilities.shape == (3, pilot.CLASSES)
    np.testing.assert_array_equal(probabilities, expected)
    assert result["validation"]["weighted_loss"] == pytest.approx(loss.item())
