"""CPU fixtures for interpolation, projected energy, and paired recall."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cv_final_project.bottle_oracle_diagnostics import (
    bootstrap_classification, centered_subspace, energies, interpolate,
)


def test_interpolation_preserves_exact_endpoints():
    forecast = torch.tensor([[2.0, -1.0]])
    actual = torch.tensor([[-2.0, 3.0]])
    assert interpolate(forecast, actual, 0) is forecast
    assert interpolate(forecast, actual, 1) is actual
    torch.testing.assert_close(interpolate(forecast, actual, 0.25), torch.tensor([[1.0, 0.0]]))


def test_permutation_null_preserves_rank_and_moves_directions():
    coefficient = np.array([[2, 7, 1], [0, 7, 1], [1, 7, 1]], dtype=np.float32)
    centered, basis, _, _ = centered_subspace(coefficient)
    assert basis.shape == (3, 1)
    residual = np.array([[2.0, 1.0, 0.0], [1.0, 2.0, 0.0]])
    permutations = np.array([[0, 1, 2], [2, 1, 0]])
    report, draws, null = energies(
        residual, centered, basis, permutations, np.array([0, 1]), np.array([[0, 1], [1, 1]]))
    np.testing.assert_allclose(report["share"], 0.5)
    np.testing.assert_allclose(report["projected_mse"], 2.5)
    np.testing.assert_allclose(draws["share"], [0.5, 0.2])
    np.testing.assert_allclose(null, [0.5, 0.0])


def test_recall_is_undefined_when_bootstrap_omits_failure():
    target = np.array([0, 1, 2])
    prediction = np.eye(3)
    point, draws = bootstrap_classification(
        target, prediction, np.array([0, 1, 0]), np.array([[0, 1], [0, 0]]))
    assert point["failure_recall"] == 1
    assert draws["failure_recall"][0] == 1
    assert np.isnan(draws["failure_recall"][1])
