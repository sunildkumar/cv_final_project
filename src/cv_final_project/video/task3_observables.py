"""Read-only diagnostics for the pinned LIBERO Task 3 Panda environment.

Rows align with video frames, starting at the settled reset. Positions and
rotations are world-space body (bowl) or grip-site poses. Distances are metres.
Drawer qpos is the signed native slide coordinate. Gripper opening is finger
joint separation, without a fingertip mesh correction.
"""

from time import perf_counter

import numpy as np


SHAPES = {
    "bowl_pos": (3,),
    "bowl_rot": (3, 3),
    "gripper_pos": (3,),
    "gripper_rot": (3, 3),
    "gripper_qpos": (2,),
    "gripper_opening": (),
    "drawer_qpos": (),
    "bowl_in_drawer": (),
    "drawer_closed": (),
}


class Observer:
    """Instantiate after final reset restoration, then capture once per step."""

    def __init__(self, simulator):
        start = perf_counter()
        self.env = simulator.env
        goals = {state[0].lower(): state for state in self.env.parsed_problem["goal_state"]}
        self.inside = goals["in"]
        self.closed = goals["close"]
        _, bowl, drawer = self.inside
        if set(goals) != {"in", "close"} or self.closed[1] != drawer:
            raise ValueError("expected the Task 3 drawer goal")
        self.bowl = self.env.obj_body_id[bowl]
        robot = self.env.robots[0]
        self.grip = robot.eef_site_id
        self.fingers = list(robot._ref_gripper_joint_pos_indexes)
        joint, = self.env.object_sites_dict[drawer].joints
        self.drawer = self.env.sim.model.get_joint_qpos_addr(joint)
        self.rows = {key: [] for key in SHAPES}
        self.seconds = perf_counter() - start
        self.capture()

    def capture(self):
        start = perf_counter()
        data = self.env.sim.data
        # MuJoCo exposes mutable views. Snapshot before the next simulation step.
        self.rows["bowl_pos"].append(data.body_xpos[self.bowl].copy())
        self.rows["bowl_rot"].append(data.body_xmat[self.bowl].reshape(3, 3).copy())
        self.rows["gripper_pos"].append(data.site_xpos[self.grip].copy())
        self.rows["gripper_rot"].append(data.site_xmat[self.grip].reshape(3, 3).copy())
        fingers = data.qpos[self.fingers]
        self.rows["gripper_qpos"].append(fingers)
        self.rows["gripper_opening"].append(fingers[0] - fingers[1])
        self.rows["drawer_qpos"].append(float(data.qpos[self.drawer]))
        self.rows["bowl_in_drawer"].append(bool(self.env._eval_predicate(self.inside)))
        self.rows["drawer_closed"].append(bool(self.env._eval_predicate(self.closed)))
        self.seconds += perf_counter() - start

    def arrays(self):
        start = perf_counter()
        result = {key: np.asarray(values) for key, values in self.rows.items()}
        self.seconds += perf_counter() - start
        return result


def validate_observables(arrays, success):
    """Check alignment with transition outcomes, including the initial negative."""
    expected = np.r_[False, np.asarray(success, dtype=bool)]
    for key, shape in SHAPES.items():
        values = arrays[key]
        kind = "b" if key in ("bowl_in_drawer", "drawer_closed") else "f"
        if (values.shape != (len(expected), *shape) or values.dtype.kind != kind
                or not np.isfinite(values).all()):
            raise ValueError(f"invalid frame-aligned observable {key}")
    achieved = arrays["bowl_in_drawer"] & arrays["drawer_closed"]
    if not np.array_equal(achieved, expected):
        raise ValueError("drawer predicates disagree with simulator success")
    fingers = arrays["gripper_qpos"]
    if not np.allclose(arrays["gripper_opening"], fingers[:, 0] - fingers[:, 1]):
        raise ValueError("gripper opening disagrees with joint positions")
