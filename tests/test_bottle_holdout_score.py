import numpy as np
import pytest

pytest.importorskip("torch")

from cv_final_project.bottle_holdout_score import confusion_draws, score_arms, warnings
from cv_final_project.bottle_paper_metrics import SceneSummary


def test_invalid_response_counts_as_false_negative():
    scene = np.array([760, 760, 761])
    y = np.array([0, 1, 2])
    draws = SceneSummary(scene)
    matrix, metrics = confusion_draws(draws, y, np.array([3, 1, 2]), scene)
    np.testing.assert_array_equal(matrix[0], [[0, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0]])
    np.testing.assert_allclose(metrics[0, 0], 2 / 3)
    np.testing.assert_allclose(metrics[0, 7:10], [0, 1, 1])


def test_equal_seed_pairs_share_bootstrap_draws():
    scene = np.array([760, 761, 762])
    y = np.arange(3)
    draws = SceneSummary(scene)
    prediction = np.stack([y, y, y])
    results = score_arms(draws, y, scene, {"spatial_forecast": prediction,
                                            "spatial_direct": prediction})
    assert results["contrasts"]["spatial_forecast_minus_spatial_direct"] == {
        "value": 0, "ci95": [0, 0], "defined_draws": 2000}


def test_warning_fixed_threshold_and_gap():
    scene = np.array([760, 761])
    episodes = [
        dict(index=0, scene_id=760, episode_id="a", terminal_frame=65, native_end=65, subtype="tip"),
        dict(index=1, scene_id=761, episode_id="b", terminal_frame=65, native_end=65, subtype="stable_upright"),
    ]
    meta = dict(episode=np.array([0, 0, 1, 1]), end=np.array([15, 25, 15, 35]))
    scores = {name: np.full(4, .8) for name in ("current","forecast","clock")}
    report, _ = warnings(meta, episodes, scores, SceneSummary(scene))
    primary = report["budgets"]["10"]["arms"]
    assert primary["current"]["threshold"] == .75
    assert primary["current"]["timely"]["value"] == 1
    assert primary["current"]["false_alarm"]["value"] == 0
    assert primary["clock"]["timely"]["value"] == 0
