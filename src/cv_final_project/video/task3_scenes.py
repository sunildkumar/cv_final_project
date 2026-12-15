"""Bounded Task 3 placement proposals and MuJoCo qualification."""

import numpy as np

from .collection import write_json


# Half widths in metres, final entry is per-joint Panda offset in radians.
BOUNDS = {
    "original": (.025, .010, .025, .010, 0.),
    "moderate": (.060, .030, .050, .030, .035),
    "aggressive": (.100, .050, .075, .050, .070),
}
BOWL = "akita_black_bowl_1"
BOTTLE = "wine_bottle_1"
CABINET = "white_cabinet_1"
RACK = "wine_rack_1"
DRAWER = CABINET + "_bottom_level"


def propose(bounds, seed, candidate):
    rng = np.random.default_rng([seed, candidate])
    bowl, cabinet, bottle, rack, arm = BOUNDS[bounds]

    def xy(x, y, width):
        return (np.array([x, y]) + rng.uniform(-width, width, 2)).tolist()

    return dict(candidate=candidate, bowl_xy=xy(.03, -.05, bowl),
                cabinet_xy=xy(0, .30, cabinet), bottle_xy=xy(-.15, .05, bottle),
                rack_xy=xy(-.10, -.30, rack), drawer=float(rng.uniform(-.1599, -.1401)),
                arm_delta=rng.uniform(-arm, arm, 7).tolist())


def collision(sim):
    model, data = sim.model, sim.data
    for contact in data.contact[:data.ncon]:
        names = [model.body_id2name(model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2)]
        groups = {next((name for name in (BOWL, BOTTLE, CABINET, RACK) if body.startswith(name)), body)
                  for body in names}
        if "table" in groups or "world" in groups or len(groups) == 1:
            continue
        if groups.intersection((BOWL, BOTTLE, CABINET, RACK)) or contact.dist < -.001:
            return "contact " + "/".join(names)
    return None


def place(simulator, proposal, nominal):
    sim = simulator.sim
    model, data = sim.model, sim.data
    simulator.set_state(nominal)
    for name, field in ((BOWL, "bowl_xy"), (BOTTLE, "bottle_xy")):
        start, _ = model.get_joint_qpos_addr(name + "_joint0")
        data.qpos[start:start + 2] = proposal[field]
    for name, field in ((CABINET, "cabinet_xy"), (RACK, "rack_xy")):
        model.body_pos[model.body_name2id(name + "_main"), :2] = proposal[field]
    drawer = model.get_joint_qpos_addr(DRAWER)
    data.qpos[drawer] = proposal["drawer"]
    arm = [model.get_joint_qpos_addr(f"robot0_joint{i}") for i in range(1, 8)]
    data.qpos[arm] += proposal["arm_delta"]
    data.qvel[:] = 0
    data._data.qacc_warmstart[:] = 0
    sim.forward()
    problem = collision(sim)
    if problem:
        return problem

    # Let free objects settle for 0.2 s with arm and fingers held at their
    # proposed starting pose. No policy actions or video frames elapse here.
    robot = np.r_[arm, simulator.robots[0]._ref_gripper_joint_pos_indexes]
    joints = data.qpos[robot].copy()
    bodies = [model.body_name2id(name + "_main") for name in (BOWL, BOTTLE)]
    positions = data.body_xpos[bodies].copy()
    for _ in range(round(.2 / model.opt.timestep)):
        sim.step()
        data.qpos[robot] = joints
        data.qvel[robot] = 0
        problem = collision(sim)
        if problem:
            return problem
    sim.forward()
    if not np.isfinite(simulator.get_sim_state()).all():
        return "nonfinite state"
    if np.max(np.abs(data.body_xpos[bodies] - positions)) > .003 or np.max(np.abs(data.qvel)) > .05:
        return "unstable placement"
    if not -.16 <= data.qpos[drawer] < -.14 or simulator.check_success():
        return "drawer outside initial open range or goal already reached"
    for i in range(model.njnt):
        if model.jnt_limited[i]:
            low, high = model.jnt_range[i]
            if not low - .001 <= data.qpos[model.jnt_qposadr[i]] <= high + .001:
                return "joint limit"
    return None


def sample_scene(simulator, bounds, seed, path):
    nominal = simulator.get_sim_state().copy()
    report = dict(bounds=bounds, scene_seed=seed, rejected=[])
    for candidate in range(100):
        proposal = propose(bounds, seed, candidate)
        problem = place(simulator, proposal, nominal)
        if problem:
            report["rejected"].append(dict(proposal, reason=problem))
            continue
        report["accepted"] = proposal
        write_json(path, report)
        return
    write_json(path, report)
    raise RuntimeError(f"no valid placement after 100 proposals, see {path}")
