import json

import numpy as np
import pytest

from cv_final_project.video.task3 import Plan, collect_scene


def plan(pilot=False):
    return Plan(0.02, 0.05, pilot, "policy", "revision", "assets")


def test_schedule():
    rows = [r for scene in range(200) for r in plan().attempts(scene)]
    assert [sum(r["split"] == split for r in rows) for split in ("train", "validation", "test")] == [700, 150, 150]
    assert len({r["noise_seed"] for r in rows}) == 1000
    assert len({r["scene_seed"] for r in rows}) == 200
    assert [r["noise_std"] for r in rows[:5]] == [0, .02, .02, .05, .05]
    assert next(plan(True).attempts(0))["scene_seed"] != rows[0]["scene_seed"]


class Runtime:
    task = "drawer"
    task_bddl_sha256 = "task"
    provenance = {}
    count = 0
    drift = False

    def run(self, *args, **kwargs):
        self.count += 1
        kwargs["snapshot"].touch()
        return dict(initial_state=np.array([self.count if self.drift else 1]),
                    frames=np.zeros((2, 16, 16, 3), dtype=np.uint8),
                    actions=np.zeros((1, 7)), proposed_actions=np.zeros((1, 7)),
                    success=[True], rewards=[1.], terminated=[True], truncated=[False])


def test_resume_and_integrity(tmp_path):
    runtime = Runtime()
    collect_scene(tmp_path, plan(), 0, runtime)
    collect_scene(tmp_path, plan(), 0, runtime)
    assert runtime.count == 5
    path = tmp_path / "scene-0000/attempt-0"
    assert json.loads((path / "receipt.json").read_text())["first_success_frame"] == 1
    (path / "trajectory.npz").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="damaged"):
        collect_scene(tmp_path, plan(), 0, runtime)


def test_reset_drift(tmp_path):
    runtime = Runtime()
    runtime.drift = True
    with pytest.raises(RuntimeError, match="reset mismatch"):
        collect_scene(tmp_path, plan(), 0, runtime)


def test_noise_preserves_out_of_range_gripper_command():
    from cv_final_project.video.collection import perturb_action

    action = np.full((1, 7), 1.03, dtype=np.float32)
    actual = perturb_action(action, mode="action_noise", step=0, start_step=0,
                            noise_std=.05, rng=np.random.default_rng(7), preserve_gripper=True)
    assert actual[0, 6] == action[0, 6]
    assert np.max(np.abs(actual[0, :6])) <= 1
