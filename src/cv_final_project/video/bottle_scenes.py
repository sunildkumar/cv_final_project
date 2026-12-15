"""Physics qualification for independently jittered LIBERO Goal 2 starts."""

import numpy as np

from .collection import write_json
from .three_pilot import descendants

FREE = {"wine_bottle_1": .040, "akita_black_bowl_1": .020,
        "cream_cheese_1": .020, "plate_1": .020}
CABINET = "wooden_cabinet_1"


def sample_scene(simulator, seed, path):
    sim = simulator.sim
    m, d = sim.model, sim.data
    nominal = simulator.get_sim_state().copy()
    cabinet = m.body_name2id(CABINET + "_main")
    cabinet_xy = m.body_pos[cabinet, :2].copy()
    free_qpos = [m.get_joint_qpos_addr(name + "_joint0")[0] for name in FREE]
    arm = [m.get_joint_qpos_addr(f"robot0_joint{i}") for i in range(1, 8)]
    held = np.r_[arm, simulator.robots[0]._ref_gripper_joint_pos_indexes]
    groups = {}
    for name in (*FREE, CABINET, "flat_stove_1", "wine_rack_1"):
        root = m.body_name2id(name + "_main")
        groups.update(dict.fromkeys(descendants(m.body_parentid, root), name))
    free_bodies = [m.body_name2id(name + "_main") for name in FREE]

    def collision():
        for c in d.contact[:d.ncon]:
            i, j = (int(m.geom_bodyid[g]) for g in (c.geom1, c.geom2))
            a, b = groups.get(i), groups.get(j)
            if a is not None and b is not None and a != b:
                return "inter-object contact " + a + "/" + b
            if (a is None) != (b is None):
                other = i if a is None else j
                if (m.body_id2name(other) or "").startswith(("robot", "gripper")):
                    return "robot-object contact"
        return None

    rejected = []
    for candidate in range(100):
        rng = np.random.default_rng([seed, candidate])
        proposal = dict(candidate=candidate,
                        free_delta={name: rng.uniform(-width, width, 2).tolist()
                                    for name, width in FREE.items()},
                        cabinet_delta=rng.uniform(-.022, .022, 2).tolist(),
                        arm_delta=rng.uniform(-.035, .035, 7).tolist())
        simulator.set_state(nominal)
        for name, start in zip(FREE, free_qpos, strict=True):
            d.qpos[start:start + 2] += proposal["free_delta"][name]
        m.body_pos[cabinet, :2] = cabinet_xy + proposal["cabinet_delta"]
        d.qpos[arm] += proposal["arm_delta"]
        d.qvel[:] = 0
        d._data.qacc_warmstart[:] = 0
        sim.forward()
        reason = collision()
        start = d.body_xpos[free_bodies].copy()
        anchored = d.qpos[held].copy()
        if reason is None:
            for _ in range(round(.2 / m.opt.timestep)):
                sim.step()
                d.qpos[held] = anchored
                d.qvel[held] = 0
                if reason := collision():
                    break
            sim.forward()
        if reason is None and (
                not np.isfinite(simulator.get_sim_state()).all()
                or np.max(np.abs(d.body_xpos[free_bodies] - start)) > .003
                or np.max(np.abs(d.qvel)) > .05):
            reason = "unstable settlement"
        if reason is None and simulator.check_success():
            reason = "goal already true"
        if reason is None and any(
            m.jnt_limited[i] and not m.jnt_range[i, 0] - .001
            <= d.qpos[m.jnt_qposadr[i]] <= m.jnt_range[i, 1] + .001
            for i in range(m.njnt)
        ):
            reason = "joint limit"
        if reason is None:
            write_json(path, dict(scene_seed=seed, accepted=proposal, rejected=rejected))
            return
        rejected.append(dict(proposal, reason=reason))
    write_json(path, dict(scene_seed=seed, rejected=rejected))
    raise RuntimeError(f"no valid placement after 100 proposals, see {path}")
