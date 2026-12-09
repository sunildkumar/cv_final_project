import numpy as np

from cv_final_project.horizon_curves import bootstrap_ap, contrasts, interval


def test_weighted_ap_groups_ties_and_skips_only_undefined_draws():
    result = bootstrap_ap(np.array([1, 0, 0]), np.array([.5, .5, .2]), np.array([0, 1, 1]),
                          np.array([[1, 1], [2, 1], [0, 2], [1, 0]]))
    np.testing.assert_allclose(result, [.5, 2/3, np.nan, 1])
    assert interval(result)["valid_draws"] == 2


def test_zero_horizon_omits_auxiliary_pairs():
    assert all(not name.endswith("-1") for pair in contrasts(0) for name in pair)
    assert ("vjepa-gru-1", "vjepa-gru-0") in contrasts(64)
