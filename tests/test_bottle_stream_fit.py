"""Matched classifier fit, checkpoint selection, and prediction evidence."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cv_final_project import bottle_stream_fit
from cv_final_project.bottle_stream import stream_classification_metrics


@pytest.fixture
def fit_data():
    rng = np.random.default_rng(123)
    features = rng.normal(size=(14, 1024)).astype(np.float32)
    features[0:3, 0] = (1, 2, 3)
    features[3:6, 0] = (20, 30, 40)
    arrays = {
        "current": np.arange(8),
        "future": np.array([0, 1, 2, 3, 4, 5, 6, -1]),
        "target": np.array([0, 1, 2, 0, 1, 2, -1, 0]),
        "train": np.array([True] * 3 + [False] * 5),
        "scene": np.array([0] * 3 + [1] * 5),
        "end": np.arange(8) * 20 + 15,
        "episode": np.array([0] * 3 + [1] * 5),
    }
    return features, arrays


def test_matched_fit_artifacts_and_selection(tmp_path, monkeypatch, fit_data):
    monkeypatch.setattr(bottle_stream_fit, "EPOCHS", 2)
    features, arrays = fit_data
    events = []
    result = bottle_stream_fit.fit(features, arrays, tmp_path, events.append)
    assert result["membership"] == {
        "train": {"rows": 3, "scenes": 1, "episodes": 1},
        "validation": {"rows": 3, "scenes": 1, "episodes": 1},
    }
    records = [json.loads(line) for line in (tmp_path / result["epochs_file"]).read_text().splitlines()]
    assert len(events) == len(records) == 8
    assert events[0]["D2/epoch"] == 1
    assert result["arms"]["D1"]["majority_class"] == 0
    assert result["arms"]["D1"]["best_epoch"] is None

    with np.load(tmp_path / result["validation_predictions_file"]) as predictions:
        np.testing.assert_array_equal(predictions["row"], [3, 4, 5])
        np.testing.assert_array_equal(predictions["end"], arrays["end"][3:6])
        # Identical paired inputs give the same controls under the shared fit seed.
        np.testing.assert_array_equal(predictions["D6_probability"], predictions["D7_probability"])
        for arm, summary in result["arms"].items():
            scores = stream_classification_metrics(predictions["target"], predictions[f"{arm}_prediction"])
            for key, value in scores.items():
                assert summary["validation"][key] == value
            if arm == "D1":
                continue
            arm_records = [row for row in records if row["arm"] == arm]
            best = max(arm_records, key=lambda row: row["validation"]["macro_f1"])
            assert summary["best_epoch"] == best["epoch"]
            checkpoint = torch.load(tmp_path / summary["checkpoint"], map_location="cpu")
            assert checkpoint["epoch"] == best["epoch"]
            if arm != "D2":
                assert checkpoint["mean"][0].item() == pytest.approx(2.0)
                assert checkpoint["scale"][0].item() == pytest.approx(np.sqrt(2 / 3))


def test_fit_rejects_scene_leakage_before_creating_artifacts(tmp_path, fit_data):
    features, arrays = fit_data
    arrays["scene"][3] = arrays["scene"][0]
    with pytest.raises(ValueError, match="overlap on scene"):
        bottle_stream_fit.fit(features, arrays, tmp_path, lambda _: None)
    assert not list(tmp_path.iterdir())


def test_oracle_uses_matched_future_at_validation(tmp_path, monkeypatch, fit_data):
    monkeypatch.setattr(bottle_stream_fit, "EPOCHS", 1)
    features, arrays = fit_data
    arrays["future"][3] = 10
    result = bottle_stream_fit.fit(features, arrays, tmp_path, lambda _: None)

    # Only one validation input differs. The training rows and model seed match.
    with np.load(tmp_path / result["validation_predictions_file"]) as predictions:
        persistence = predictions["D6_probability"]
        oracle = predictions["D7_probability"]
        np.testing.assert_array_equal(persistence[1:], oracle[1:])
        assert not np.allclose(persistence[0], oracle[0])
