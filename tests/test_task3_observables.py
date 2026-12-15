from types import SimpleNamespace

import numpy as np
import pytest

from cv_final_project.video.task3_observables import Observer, validate_observables


def test_snapshots_include_reset_and_terminal_and_use_native_goal():
    data = SimpleNamespace(
        body_xpos=np.zeros((1, 3)), body_xmat=np.eye(3).reshape(1, 9),
        site_xpos=np.ones((1, 3)), site_xmat=np.eye(3).reshape(1, 9),
        qpos=np.array([0.03, -0.025, -0.1]),
    )
    inside = ["in", "bowl", "bottom"]
    closed = ["close", "bottom"]
    predicates = {"in": False, "close": False}

    def evaluate(state):
        assert state is inside or state is closed
        return predicates[state[0]]

    env = SimpleNamespace(
        sim=SimpleNamespace(data=data, model=SimpleNamespace(get_joint_qpos_addr={"slide": 2}.get)),
        parsed_problem={"goal_state": [closed, inside]},
        obj_body_id={"bowl": 0},
        object_sites_dict={"bottom": SimpleNamespace(joints=["slide"])},
        robots=[SimpleNamespace(eef_site_id=0, _ref_gripper_joint_pos_indexes=[0, 1])],
        _eval_predicate=evaluate,
    )
    observer = Observer(SimpleNamespace(env=env))
    data.body_xpos[0, 2] = 0.2
    data.site_xpos[0, 2] = 0.3
    data.body_xmat[0] = data.site_xmat[0] = np.diag([-1., -1., 1.]).flatten()
    data.qpos[:2] = [0.01, -0.01]
    predicates["in"] = True
    observer.capture()
    data.qpos[2] = 0
    predicates["close"] = True
    observer.capture()
    arrays = observer.arrays()
    validate_observables(arrays, [False, True])
    np.testing.assert_allclose(arrays["bowl_pos"][:, 2], [0, 0.2, 0.2])
    np.testing.assert_allclose(arrays["gripper_pos"][:, 2], [1, 0.3, 0.3])
    for name in ("bowl_rot", "gripper_rot"):
        np.testing.assert_array_equal(arrays[name][:, 0, 0], [1, -1, -1])
    np.testing.assert_allclose(arrays["gripper_opening"], [0.055, 0.02, 0.02])
    np.testing.assert_allclose(arrays["drawer_qpos"], [-0.1, -0.1, 0])
    np.testing.assert_array_equal(arrays["bowl_in_drawer"], [False, True, True])
    np.testing.assert_array_equal(arrays["drawer_closed"], [False, False, True])
    assert observer.seconds >= 0

    with pytest.raises(ValueError, match="predicates"):
        validate_observables(arrays, [True, True])
    with pytest.raises(ValueError, match="frame-aligned"):
        validate_observables(arrays, [True])
    arrays["gripper_opening"][0] = 1
    with pytest.raises(ValueError, match="opening"):
        validate_observables(arrays, [False, True])
    arrays["bowl_pos"][0, 0] = np.nan
    with pytest.raises(ValueError, match="frame-aligned"):
        validate_observables(arrays, [False, True])
