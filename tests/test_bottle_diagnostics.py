import numpy as np
import pytest

from cv_final_project.bottle_diagnostics import diagnostics, frozen_scores, scene_class_means


def fixture():
    current = np.array([[2., 0.], [4., 0.], [0., 0.], [2., 0.]])
    actual = np.array([[3., 0.], [5., 0.], [1., 0.], [3., 0.]])
    forecast = np.array([[2., 0.], [5., 0.], [2., 0.], [5., 0.]])
    mean = np.array([2., 1., 3., -1.])
    scale = np.array([5., 2., 4., 2.])
    weights = np.array([5., 2., 8., 0., 1.])
    return current, np.stack((actual, current, forecast, forecast)), {
        "mean": mean, "scale": scale, "weights": weights,
    }


def test_oracle_changes_only_future_slot_and_uses_raw_weight_direction():
    current, futures, state = fixture()
    logits, future_part, direction = frozen_scores(current, futures, state, "oracle")
    np.testing.assert_array_equal(direction, [2, 0])
    np.testing.assert_array_equal(logits[0], [0, 6, -6, 0])
    np.testing.assert_array_equal(logits[1] - logits[0], [-2, -2, -2, -2])
    np.testing.assert_array_equal(logits[2] - logits[0], [-2, 0, 2, 4])
    np.testing.assert_array_equal(future_part[2] - future_part[0], [-2, 0, 2, 4])
    row = diagnostics(np.array([1, 1, 0, 0]), futures, logits, future_part, direction, 0)[2]
    assert row["class_stats"]["stable"]["joint_logit"]["mean_signed_error"] == -1
    assert row["class_stats"]["unstable"]["joint_logit"]["mean_signed_error"] == 3
    assert row["class_stats"]["unstable"]["future_contribution"]["error_sd"] == 1
    assert row["future_contribution"]["variance_ratio"] == pytest.approx(1.125)
    assert row["projected_mse_ratio_vs_identity"] == 1.5
    assert row["global_mse_ratio_vs_identity"] == 1.5


def test_future_only_replaces_both_slots_and_sums_raw_directions():
    current, futures, state = fixture()
    logits, future_part, direction = frozen_scores(current, futures, state, "future")
    np.testing.assert_array_equal(direction, [3, 1])
    np.testing.assert_array_equal(logits[2] - logits[0], [-3, 0, 3, 6])
    np.testing.assert_array_equal(logits, future_part + 1)


def test_zero_direction_and_constant_scores_are_undefined_for_ratios():
    current, futures, state = fixture()
    state["weights"][2:] = 0
    logits, future_part, direction = frozen_scores(current, futures, state, "oracle")
    row = diagnostics(np.array([1, 1, 0, 0]), futures, logits, future_part, direction, 0)[1]
    assert row["projected_feature_mse"] is None
    assert row["future_contribution"]["pearson"] is None
    assert row["future_contribution"]["variance_ratio"] is None
    assert row["joint_logit"]["variance_ratio"] == 1


def test_frozen_scores_rejects_invalid_scaler():
    current, futures, state = fixture()
    state["scale"][0] = 0
    with pytest.raises(ValueError, match="invalid pooled feature"):
        frozen_scores(current, futures, state, "oracle")


def test_scene_class_means_keep_all_attempts_and_pair_draws():
    labels = np.array([1, 1, 0, 1, 0])
    groups = [np.array([0, 1, 2]), np.array([3]), np.array([4])]
    draws = np.array([[0, 0, 1], [1, 1, 1], [0, 1, 2]])
    values = np.array([[0., 4., 2., 6., 8.], [0., 8., 4., 12., 16.]])
    actual = scene_class_means(labels, groups, draws, values)
    np.testing.assert_allclose(actual, [
        [[2.8, 2.], [6., np.nan], [10. / 3., 5.]],
        [[5.6, 4.], [12., np.nan], [20. / 3., 10.]],
    ])
