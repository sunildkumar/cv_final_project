import numpy as np
import pytest

pytest.importorskip("torch")

from cv_final_project.bottle_phase_diagnostics import (
    classification, clock_fit, clock_predict, reconstruction,
)


def test_clock_prior_decision_tie_and_unseen_bin():
    train_end = np.array([15] * 7 + [35] * 3)
    labels = np.array([0, 0, 0, 0, 1, 1, 2, 0, 0, 1])
    fit = clock_fit(train_end, labels)
    probability, decision, seen = clock_predict(fit, np.array([15, 35, 55]))
    np.testing.assert_array_equal(seen, [True, True, False])
    np.testing.assert_array_equal(decision, [2, 0, 0])
    np.testing.assert_allclose(probability[2], [0.6, 0.3, 0.1])
    np.testing.assert_allclose(probability.sum(1), 1)


def test_clock_exact_tie_prefers_majority_then_class_order():
    # Within the first bin, classes 0 and 1 are equally enriched despite
    # different absolute counts. The second bin makes class 1 the majority.
    fit = clock_fit(np.array([15] * 3 + [35] * 5), np.array([0, 1, 1, 0, 1, 1, 2, 2]))
    _, predicted, _ = clock_predict(fit, np.array([15]))
    assert predicted.tolist() == [1]


def test_reconstruction_excludes_unsupported_and_tracks_undefined_draws():
    meta = {
        "target": np.array([1, 2, 1, 0]),
        "terminal_frame": np.array([18, 19, 35, -1]),
        "end": np.full(4, 15),
        "scene": np.array([0, 1, 0, 1]),
        "episode": np.arange(4),
        "first_terminal": np.array(["tip", "stable_upright", "tip", "censored"]),
    }
    draws = np.array([[0, 0], [1, 1], [0, 1]])
    result = reconstruction(meta, np.array([[5, 2, 50, 7], [7, 2, 50, 6]]),
                            np.array([8, 6, 60, 7]), meta["scene"], draws)
    comparison = result["matched"]["lead"]["contrast"]
    assert comparison["mlp"] == {"mean": 4.0, "ci95": [4.0, 4.0], "defined_draws": 1}
    assert result["matched"]["lead"]["retained"]["fail"]["windows"] == 1
    assert result["matched"]["lead_elapsed"]["contrast"] is None


def test_classification_retains_undefined_recall_draws_in_support_accounting():
    y = np.array([0, 1, 2])
    scene = np.array([0, 1, 1])
    draws = np.array([[0, 0], [1, 1], [0, 1]])
    arms = {"current": y[None, :], "elapsed": y[None, :], "constant": np.zeros((1, 3), dtype=int)}
    result = classification(y, arms, scene, draws)
    assert result["current_minus_elapsed"]["balanced_accuracy"]["defined_draws"] == 1
    assert result["current_minus_elapsed"]["failure_recall"]["defined_draws"] == 2
    assert result["current_minus_elapsed"]["macro_f1"]["ci95"] == [0.0, 0.0]
