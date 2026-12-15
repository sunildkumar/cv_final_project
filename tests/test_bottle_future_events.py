import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cv_final_project.bottle_future_events import (
    DRAWS, SCORE_ARMS, event_scores, fit_probes, scene_confusion, summarize_validation,
)


def test_tipping_and_support_have_independent_balanced_readouts():
    x = torch.tensor([[-2., -1., 1.], [-2., 1., 1.], [2., -1., 1.], [2., 1., 1.]], device="cpu")
    truth = np.asarray([[False, False], [False, True], [True, False], [True, True]])
    probes = fit_probes(x, truth)
    np.testing.assert_array_equal(event_scores(probes, x) >= 0, truth)
    assert probes["scale"][-1] == 1
    with pytest.raises(ValueError, match="both training classes"):
        fit_probes(x, np.zeros_like(truth))


def test_bootstrap_reports_undefined_draws_and_uses_same_scene_draws():
    truth = np.asarray([[True, False], [False, False], [False, True], [False, False]])
    scene = np.asarray([2, 2, 6, 6])
    groups = np.asarray([0, 0, 1, 1])
    correct = 2 * truth.astype(float) - 1
    current = np.full(truth.shape, -1.)
    counts = np.tile([[1, 1], [0, 2]], (DRAWS // 2, 1))
    arrays = {
        "future_truth": truth, "scene": scene, "bootstrap_scene": np.unique(scene),
        "bootstrap_scene_counts": counts,
        **{f"{arm}/score": (current if arm == "current" else correct) for arm in SCORE_ARMS},
    }
    result = summarize_validation(arrays)
    np.testing.assert_array_equal(scene_confusion(truth, correct, groups, 2).sum(0), [[3, 0, 0, 1]] * 2)
    assert result["scores"]["current"]["tipped"]["precision"] is None
    assert result["scores"]["mlp"]["tipped"]["balanced_accuracy"] == 1
    interval = result["interval_vs_current"]["mlp"]["tipped"]["balanced_accuracy"]
    assert interval == {"ci95": [0.5, 0.5], "defined_draws": DRAWS // 2}
