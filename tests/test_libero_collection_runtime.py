"""Exercise the real runtime loop with CPU tensors and a tiny fake simulator."""
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


def test_runtime_alignment_and_intervention_after_postprocessing(monkeypatch):
    torch = pytest.importorskip("torch")
    from cv_final_project.video.collection_runtime import LiberoRuntime
    calls = []
    def module(name, **values):
        m = ModuleType(name)
        m.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, m)
    module("lerobot.envs.utils", prepare_canonical_observation=lambda raw: raw)
    module("lerobot.processor", bind_relative_anchor=lambda *args: calls.append("anchor"),
           policy_output_to_transition=lambda x: x, transition_to_policy_action=lambda x: x)
    module("lerobot.utils.random_utils", set_seed=lambda seed: calls.append(seed))
    class Processor:
        def reset(self):
            calls.append("reset")
        def __call__(self, value):
            return value
    class Policy:
        config = SimpleNamespace(use_amp=False)
        def reset(self):
            calls.append("policy_reset")
        def select_action(self, obs):
            assert obs["task"] == ["task description"]
            return torch.ones((1, 7), device="cpu") * 0.5
    class Env:
        single_action_space = SimpleNamespace(contains=lambda action: True)
        step_count = 0
        def frame(self):
            return {"observation.images.image": np.full((1, 16, 16, 3), self.step_count, np.uint8)}
        def reset(self, seed):
            self.step_count = 0
            return self.frame(), {"is_success": [False]}
        def call(self, name):
            return ["task description"] if name == "task_description" else [8]
        def step(self, action):
            self.step_count += 1
            done = self.step_count == 3
            return self.frame(), [0], [done], [False], {"is_success": [done]}
    runtime = LiberoRuntime.__new__(LiberoRuntime)
    runtime.env = Env()
    runtime.plan = SimpleNamespace(max_steps=8, noise_std=0.35)
    runtime.policy = Policy()
    runtime.pre = runtime.post = runtime.env_pre = runtime.env_post = Processor()
    result = runtime.run(2026, "hold_open", 1)
    assert len(result["frames"]) == 4 and len(result["actions"]) == 3
    assert result["frames"][:, 0, 0, 0].tolist() == [0, 1, 2, 3]
    assert result["success"].tolist() == [False, False, True]
    np.testing.assert_array_equal(result["actions"][0], np.full(7, 0.5))
    np.testing.assert_array_equal(result["actions"][1], [0, 0, 0, 0, 0, 0, -1])
    np.testing.assert_array_equal(result["proposed_actions"], np.full((3, 7), 0.5))
    assert calls[:2] == [2026, "policy_reset"] and "anchor" in calls
