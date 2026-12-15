import numpy as np
import pytest

torch = pytest.importorskip("torch")
from cv_final_project.future_audit import changed, retrieval


def test_fractional_tie():
    r = retrieval(np.array([[1.0, 1.0], [0.5, 1.0]]))
    assert r == dict(queries=2, chance=1.0, ties=1, credit=1.5)


def test_patch_alignment_and_strict_threshold():
    rgb = np.zeros((5, 16, 256, 256, 3), np.uint8)
    rgb[4, 2:4, 32:48, 48:64] = 11
    rgb[4, 2:4, 32:48, 64:80] = 10
    assert np.flatnonzero(changed(rgb)).tolist() == [256 + 2 * 16 + 3]
