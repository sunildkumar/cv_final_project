"""CPU coverage for stream tuning metrics and checkpoint selection."""

import pytest

torch = pytest.importorskip("torch")

from cv_final_project.stream_tune_loop import class_weights, fit, score


CPU = torch.device("cpu")
CONFIG = {"lr": 0.1, "wd": 0.0, "beta": 0.25, "seed": 71, "batch": 4}


class _Classifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.zeros(3, device=CPU))

    def forward(self, x, second):
        if second is None:
            return x[:, :3] + self.offset
        return x[:, :3] + second[:, :3] + self.offset


class _Predictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.zeros((), device=CPU))

    def predict(self, x, grid=None):
        return x + self.offset + grid[:, 0] if grid is not None else x + self.offset

    def loss(self, x, future, grid=None, oracle=None, beta=0.0):
        return (self.predict(x, grid=grid) - future).square().mean() + beta


def _oracle(x, future):
    mean = future.mean(dim=1)
    return torch.stack((-mean, mean, torch.zeros_like(mean)), dim=-1)


def test_score_aggregates_weighted_loss_and_reports_failure_metrics():
    labels = torch.tensor([0] * 1024 + [1, 2, 2], device=CPU)
    predictions = labels.clone()
    predictions[-1] = 1
    current = torch.zeros((len(labels), 1024), device=CPU)
    second = torch.nn.functional.one_hot(predictions, num_classes=3).half()
    weights = class_weights(labels)
    metrics, probabilities = score(_Classifier(), (current, second, labels), weights)
    expected = torch.nn.functional.cross_entropy(second.float(), labels, weight=weights)
    assert metrics["loss"] == pytest.approx(expected.item())
    assert metrics["macro_f1"] == pytest.approx(7 / 9)
    assert metrics["balanced_accuracy"] == pytest.approx(5 / 6)
    assert metrics["failure_precision"] == pytest.approx(0.5)
    assert metrics["failure_recall"] == pytest.approx(1)
    torch.testing.assert_close(probabilities, second.float().softmax(dim=-1))


def test_classifier_tie_selects_and_restores_first_epoch():
    current = torch.zeros((6, 1024), device=CPU)
    labels = torch.tensor([0, 1, 2, 0, 1, 2], device=CPU)
    current[:, :3] = torch.nn.functional.one_hot(labels, num_classes=3) * 10
    batch = (current, None, labels)
    model, first_epoch = _Classifier(), _Classifier()
    best_epoch, history = fit(model, batch, batch, CONFIG, predictor=False, epochs=3)
    fit(first_epoch, batch, None, CONFIG, predictor=False, epochs=1, fixed=True)
    assert best_epoch == 1
    assert [row["val_macro_f1"] for row in history] == [1, 1, 1]
    torch.testing.assert_close(model.offset, first_epoch.offset)


def test_predictor_selects_by_validation_mse_and_scores_frozen_oracle():
    current = torch.zeros((4, 1024), device=CPU)
    grid = torch.zeros((4, 16, 1024), device=CPU, dtype=torch.float16)
    target = torch.ones_like(current)
    labels = torch.zeros(4, dtype=torch.long, device=CPU)
    train = (current, grid, target, labels)
    val = (current, grid, -target, labels)
    model = _Predictor()
    logged = []
    best_epoch, history = fit(model, train, val, CONFIG, predictor=True, oracle=_oracle,
                              epochs=3, log=logged.append)
    assert best_epoch == 1
    assert history == logged
    assert history[-1]["train_mse"] < history[0]["train_mse"]
    assert history[-1]["val_mse"] > history[0]["val_mse"]
    assert history[0]["val_loss"] == pytest.approx(history[0]["val_mse"] + CONFIG["beta"])
    assert history[0]["val_oracle_kl"] > 0
    assert history[0]["val_oracle_disagreement"] == 1.0
    assert history[0]["val_macro_f1"] == 0.0
    restored_mse = (model.predict(current, grid=grid) + target).square().mean().item()
    assert restored_mse == pytest.approx(history[0]["val_mse"])


def test_fixed_fit_uses_last_epoch_without_validation():
    current = torch.zeros((4, 1024), device=CPU)
    train = (current, None, torch.ones_like(current))
    model = _Predictor()
    with pytest.raises(ValueError, match="validation data"):
        fit(model, train, None, CONFIG, predictor=True, epochs=3)
    best_epoch, history = fit(model, train, None, CONFIG, predictor=True, epochs=3, fixed=True)
    assert best_epoch == 3
    assert set(history[-1]) == {"epoch", "train_loss", "train_mse"}
    restored_mse = (model.predict(current) - train[2]).square().mean().item()
    assert restored_mse == pytest.approx(history[-1]["train_mse"])
