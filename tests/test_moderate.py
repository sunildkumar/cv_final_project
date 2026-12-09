from collections import Counter

from cv_final_project.video.task3 import ModeratePlan


def test_moderate_schedule():
    plan = ModeratePlan("", "", "")
    rows = [r for scene in range(200) for r in plan.attempts(scene)]
    assert Counter(r["split"] for r in rows) == {"train": 700, "val": 150, "test": 150}
    assert len({r["scene_seed"] for r in rows}) == 200
    assert len({r["seed"] for r in rows}) == 1000
    assert all(r["bounds"] == "moderate" and r["sampling_scale"] == 1
               and r["noise_std"] == 0 for r in rows)


def test_annotation_namespace():
    from cv_final_project.video.annotations import identifier, relative
    row = next(ModeratePlan("", "", "").attempts(0))
    legacy = {"episode_id": "task3/scene-0000/attempt-0"}
    assert relative(row) == relative(legacy)
    assert identifier(row) != identifier(legacy)
