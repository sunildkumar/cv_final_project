import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cv_final_project.bottle_horizon_summary import ARMS, summarize_predictions
from cv_final_project.bottle_horizons import annotate_rows, fit_horizon, profiles, static_config
from cv_final_project.bottle_stream_labels import build_labels
from tests.test_bottle_stream_labels import _episode, _indexes


def test_horizon_rows_use_first_event_subtype_and_exclude_missing_future():
    events, pooled = _indexes(
        _episode(1, native=95, split="train", placement=(75, "stable_upright")),
        _episode(2, native=95, split="validation", misses=(35,), tip=45, placement=(75, "tip")),
        _episode(3, native=42, split="validation", total=43, misses=(42,)),
    )
    for horizon, positive_count in ((10, 1), (40, 2), (80, 1)):
        arrays, coverage = build_labels(events, pooled, horizon_frames=horizon)
        matched = (~arrays["train"]) & (arrays["target"] == 1) & (arrays["future"] >= 0)
        metadata = annotate_rows(arrays, events, pooled, np.flatnonzero(matched))
        assert metadata["first_terminal"].tolist() == ["unrecovered_miss"] * positive_count
        assert metadata["terminal_frame"].tolist().count(35) == positive_count
        np.testing.assert_array_equal(metadata["future"] - metadata["current_row"], horizon // 10)
        assert coverage["matched_class_counts"]["validation"]["fail"] == positive_count


def _membership():
    return {
        "row": np.arange(6), "current_row": np.arange(6), "future": np.arange(6) + 1,
        "end": np.arange(6) * 10 + 15, "scene": np.repeat([7, 8], 3), "episode": np.repeat([0, 1], 3),
        "target": np.array([0, 1, 1, 0, 2, 2]),
        "terminal_frame": np.repeat([44, 74], 3),
        "first_terminal": np.repeat(["tip", "stable_upright"], 3),
    }


def test_scene_bootstrap_pairs_fixed_seed_predictions_and_reports_rare_support():
    metadata = _membership()
    targets = metadata["target"]
    perfect = np.eye(3)[targets]
    false_negative = np.eye(3)[[0, 0, 1, 0, 2, 2]]
    probs = {2026: dict(current=false_negative, oracle=perfect, forecast=perfect),
             2027: dict(current=perfect, oracle=perfect, forecast=perfect)}
    report = summarize_predictions(metadata, probs, draws=128)
    tip = report["failure_subtypes"]["tip"]
    assert (tip["windows"], tip["episodes"], tip["scenes"]) == (2, 1, 1)
    recall = tip["recall"]["current"]
    assert recall["mean_recall"] == 0.75
    assert recall["detected_by_seed"] == {"2026": 1, "2027": 2}
    assert 0 < recall["defined_draws"] < 128
    assert tip["paired_changes"]["oracle_minus_current"]["ci95"] == [0.25, 0.25]
    assert report["failure_subtypes"]["off_target_drop"]["recall"]["oracle"]["ci95"] is None
    assert report["paired_macro_f1"]["forecast_minus_oracle"]["ci95"] == [0, 0]
    with pytest.raises(ValueError, match="invalid forecast probabilities"):
        summarize_predictions(metadata, {2026: dict(probs[2026], forecast=perfect * 2)})


def test_synthetic_fixed_training_saves_matched_probabilities(tmp_path):
    device = torch.device("cpu")
    generator = torch.Generator(device=device).manual_seed(2027)
    x = torch.randn((12, 1024), generator=generator, device=device)
    raw = {
        "x": x, "future": x.roll(1, dims=1), "grid": None,
        "train": torch.tensor([True] * 6 + [False] * 6, device=device),
        "y": torch.tensor([0, 1, 2] * 2 + _membership()["target"].tolist(), device=device),
    }
    config = static_config(40, 2027)
    assert {key: cfg["epoch"] for key, cfg in profiles(2027).items()} == {
        "current": 19, "oracle": 20, "predictor": 15, "forecast": 19,
    }
    for profile in config["profiles"].values():
        profile["epoch"] = 1
        profile["cfg"]["width"] = 4
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        logs = []
        results = fit_horizon(raw, config, _membership(), tmp_path, logs.append)
    finally:
        torch.set_num_threads(threads)
    assert len(logs) == 4
    with np.load(tmp_path / "validation.npz") as archive:
        for arm in ARMS:
            assert archive[arm].shape == (6, 3)
            np.testing.assert_allclose(archive[arm].sum(1), 1, atol=1e-6)
            assert results[arm]["fit"]["epoch"] == 1
            assert (tmp_path / f"{arm}.pt").is_file()
            assert f"{arm}/val_macro_f1" in next(record for record in logs if f"{arm}/epoch" in record)
        np.testing.assert_array_equal(archive["row"], _membership()["row"])
