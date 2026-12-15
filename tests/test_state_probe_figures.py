import runpy
from pathlib import Path
import numpy as np


def test_object_units_and_moving_boundary():
    code = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/state_probe_figures.py")
    )
    now = np.zeros((2, 7))
    future = now.copy()
    future[0] = [3, 4, 0, 0, 0, -2, -2]
    np.testing.assert_array_equal(code["errors"](future, now), [[5, 2, 2], [0, 0, 0]])
    values = {
        ("control", "truth"): future,
        ("control", "current_truth"): now,
        ("grid", "copy"): now,
    }
    rows = code["summarize"](values)
    assert [r["mean_cm"] for r in rows] == [2.5, 1, 1, 5, 2, 2]
    assert [r["n"] for r in rows] == [2, 2, 2, 1, 1, 1]
