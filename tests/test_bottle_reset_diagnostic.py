"""Exercise the reset-only boundary and retained mismatch evidence on CPU."""

from types import SimpleNamespace

import numpy as np
import pytest

from cv_final_project.video import bottle_reset_diagnostic as diagnostic


def initial_arrays():
    return dict(rgb=np.zeros((256, 256, 3), dtype=np.uint8), qpos=np.zeros(2),
                qvel=np.zeros(2), target_pos=np.zeros(3), target_rot=np.eye(3),
                body_pos=np.zeros((1, 3)), body_quat=np.ones((1, 4)))


def test_capture_interrupts_before_action(monkeypatch):
    arrays = initial_arrays()
    model = SimpleNamespace(body_pos=arrays["body_pos"], body_quat=arrays["body_quat"])
    sim = SimpleNamespace(sim=SimpleNamespace(model=model))
    wrapped = SimpleNamespace(unwrapped=SimpleNamespace(_env=sim))
    monkeypatch.setattr(diagnostic, "Observer", lambda _: SimpleNamespace(rows=[arrays]))

    class Runtime(diagnostic.ResetOnlyRuntime):
        def __init__(self):
            self.env = SimpleNamespace(_envs=[wrapped])

        def run(self, seed, mode, step, **kwargs):
            assert kwargs["native_index"] == diagnostic.make_plan(False).anchor
            assert kwargs["post_native"] is diagnostic.outcomes.stop_after_native
            self._frame({"observation.images.image": arrays["rgb"][None]})
            pytest.fail("collector advanced past captured reset")

    plan = diagnostic.make_plan(False, scene_count=3580)
    assert plan.sha256 == diagnostic.PLAN_SHA
    identity = diagnostic.expected_identity(plan, diagnostic.SCENE, 0)
    captured = diagnostic.capture(Runtime(), identity, plan, None)
    assert set(captured) == set(arrays)
    assert diagnostic.signatures(captured) == diagnostic.signatures(arrays)
    assert not np.shares_memory(captured["body_pos"], arrays["body_pos"])


def test_difference_preserves_exact_bytes():
    left = np.array([0.0, 1.0])
    right = np.array([-0.0, 1.0])
    result = diagnostic.summarize_difference(left, right)
    assert result == dict(equal=False, changed_elements=1, first_changed=[0], max_abs_delta=0.0)
