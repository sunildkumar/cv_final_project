import numpy as np
import pytest

from cv_final_project.video.task3 import DiversityPlan
from cv_final_project.video.task3_scenes import BOUNDS, propose


def test_schedule():
    plan = DiversityPlan(False, "", "", "")
    seeds = set()
    for scene in range(60):
        rows = list(plan.attempts(scene))
        assert [r["sampling_scale"] for r in rows] == [.5, 1., 1., 1.5, 2.]
        assert [r["seed"] - r["scene_seed"] for r in rows] == [1, 1, 2, 1, 1]
        assert all(r["noise_std"] == 0 for r in rows)
        seeds.add(rows[0]["scene_seed"])
    assert len(seeds) == 60
    with pytest.raises(ValueError):
        list(plan.attempts(60))


@pytest.mark.parametrize("name", BOUNDS)
def test_proposals(name):
    for i in range(20):
        p = propose(name, 42, i)
        assert p == propose(name, 42, i)
        assert -.16 < p["drawer"] < -.14
        assert np.max(np.abs(p["arm_delta"])) <= BOUNDS[name][-1]
        assert np.max(np.abs(np.subtract(p["bowl_xy"], [.03, -.05]))) <= BOUNDS[name][0]
