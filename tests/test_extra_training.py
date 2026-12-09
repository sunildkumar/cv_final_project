from cv_final_project.video.task3 import ExtraPlan
import pytest


def test_extra_schedule():
    plan = ExtraPlan("", "", "")
    rows = [r for i in range(200,340) for r in plan.attempts(i)]
    assert len({r["seed"] for r in rows}) == 700
    assert len({r["scene_seed"] for r in rows}) == 140
    assert all(r["split"] == "train" and r["sampling_scale"] == 1 and r["noise_std"] == 0 for r in rows)
    for i in (199,340):
        with pytest.raises(ValueError):
            list(plan.attempts(i))
