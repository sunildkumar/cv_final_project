import runpy
from pathlib import Path
import numpy as np

geometry = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/audit_three_geometry.py")
)["geometry"]


def test_native_geometry_boundaries():
    a = dict(
        object_pos=np.array([[0, 0, 0.01], [0.03, 0, 0.01], [0, 0, -0.018]]),
        target_pos=np.zeros((3, 3)),
        target_rot=np.tile(np.eye(3), (3, 1, 1)),
        target_size=np.array([0.03, 0.05, 0.01]),
    )
    contact = np.ones(3, bool)
    assert geometry("bowl", a, contact).tolist() == [True, False, False]
    assert geometry("bottle", a, ~contact).tolist() == [False] * 3
    assert geometry("bottle", a, contact).tolist() == [True, False, False]
    assert geometry("book", a, ~contact).tolist() == [False, False, True]
