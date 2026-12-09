"""Paired native LIBERO starts with transition and frame telemetry."""

import argparse, hashlib, json, tempfile
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from .collection import (
    CollectionPlan,
    digest,
    save_episode,
    write_rgb_video,
    validate_video,
    write_json,
)
from .task3 import with_gpu

TASKS = {
    "bowl": ("libero_goal", 8, "put the bowl on the plate", "plate_1"),
    "bottle": (
        "libero_goal",
        2,
        "put the wine bottle on top of the cabinet",
        "wooden_cabinet_1",
    ),
    "book": (
        "libero_10",
        5,
        "pick up the book and place it in the back compartment of the caddy",
        "desk_caddy_1",
    ),
}


def descendants(parent, root):
    ids = {root}
    for i, p in enumerate(parent):
        if p in ids:
            ids.add(i)
    return ids


class Observer:
    def __init__(self, simulator):
        self.env = e = simulator.env
        self.m = m = e.sim.model
        self.goals = e.parsed_problem["goal_state"]
        [(verb, obj, target)] = self.goals
        parent = next(x[3] for x in TASKS.values() if target.startswith(x[3]))
        self.obj = e.obj_body_id[obj]
        self.target = e.obj_body_id[parent]
        self.site = None if parent == target else m.site_name2id(target)
        self.robot = e.robots[0]
        self.names = [m.body_id2name(i) or "" for i in range(m.nbody)]
        self.left = descendants(m.body_parentid, self.names.index("gripper0_leftfinger"))
        self.right = descendants(m.body_parentid, self.names.index("gripper0_rightfinger"))
        self.objects = descendants(m.body_parentid, self.obj)
        self.targets = descendants(m.body_parentid, self.target)
        self.cam = m.camera_name2id("agentview")
        self.rows = []
        self.contacts = []
        self.offsets = [0]
        self.seconds = 0
        self.capture()

    def capture(self):
        start = perf_counter()
        d = self.env.sim.data
        m = self.m
        others = set()
        for c in d.contact[: d.ncon]:
            a, b = map(int, m.geom_bodyid[[c.geom1, c.geom2]])
            self.contacts.append((a, b))
            if a in self.objects and b not in self.objects:
                others.add(b)
            if b in self.objects and a not in self.objects:
                others.add(a)
        self.offsets.append(len(self.contacts))
        fingers = d.qpos[list(self.robot._ref_gripper_joint_pos_indexes)]
        row = dict(
            qpos=d.qpos,
            qvel=d.qvel,
            sim_time=float(d.time),
            gripper_qpos=fingers,
            gripper_opening=fingers[0] - fingers[1],
            left_contact=bool(others & self.left),
            right_contact=bool(others & self.right),
            target_contact=bool(others & self.targets),
            support_contact=any(
                not self.names[i].startswith(("robot", "gripper"))
                for i in others - self.targets
            ),
            predicates=[bool(self.env._eval_predicate(g)) for g in self.goals],
            success=bool(self.env._check_success()),
        )
        for key, kind, i in [
            ("object", "body", self.obj),
            ("target_body", "body", self.target),
            (
                "target",
                "body" if self.site is None else "site",
                self.target if self.site is None else self.site,
            ),
            ("gripper", "site", self.robot.eef_site_id),
            ("camera", "cam", self.cam),
        ]:
            row[key + "_pos"] = getattr(d, kind + "_xpos")[i]
            row[key + "_rot"] = getattr(d, kind + "_xmat")[i].reshape(3, 3)
        self.rows.append({k: np.array(v, copy=True) for k, v in row.items()})
        self.seconds += perf_counter() - start

    def arrays(self):
        return dict(
            **{k: np.stack([r[k] for r in self.rows]) for k in self.rows[0]},
            body_names=self.names,
            body_parent=self.m.body_parentid.copy(),
            contact_body=np.asarray(self.contacts, dtype=int).reshape(-1, 2),
            contact_offsets=self.offsets,
            goal=np.asarray(self.goals),
            target_size=np.zeros(3)
            if self.site is None
            else self.m.site_size[self.site].copy(),
            camera_fovy=float(self.m.cam_fovy[self.cam]),
            object_body_id=self.obj,
            target_body_id=self.target,
        )


def validate_observables(a, success, initial=False):
    y = np.r_[initial, np.asarray(success, bool)]
    if not np.array_equal(a["success"], y) or not np.array_equal(
        a["predicates"], y[:, None]
    ):
        raise ValueError("native predicate mismatch")
    offsets = np.asarray(a["contact_offsets"])
    if (
        len(offsets) != len(y) + 1
        or offsets[0] != 0
        or offsets[-1] != len(a["contact_body"])
        or np.any(np.diff(offsets) < 0)
    ):
        raise ValueError("contact offsets")
    for k, v in a.items():
        v = np.asarray(v)
        if v.dtype.kind == "f" and not np.isfinite(v).all():
            raise ValueError(k)
        if k not in {
            "body_names",
            "body_parent",
            "contact_body",
            "contact_offsets",
            "goal",
            "target_size",
            "camera_fovy",
            "object_body_id",
            "target_body_id",
        } and len(v) != len(y):
            raise ValueError(k)


def sha(v):
    return hashlib.sha256(np.asarray(v).tobytes()).hexdigest()


def save_extension(stage, result, a, row):
    c = result["continuation"]
    b = c["observables"]
    validate_observables(b, c["success"], True)
    if len(c["success"]) != 40 or not np.array_equal(
        result["frames"][-1], c["frames"][0]
    ):
        raise ValueError("extension boundary")
    for k in (
        "qpos",
        "qvel",
        "sim_time",
        "object_pos",
        "target_pos",
        "gripper_pos",
        "success",
    ):
        if not np.array_equal(a[k][-1], b[k][0]):
            raise ValueError(k)
    if not np.allclose(np.diff(b["sim_time"]), 1 / 20, atol=1e-6):
        raise ValueError("reset or clock discontinuity")
    d = stage / "continuation"
    d.mkdir()
    write_rgb_video(d / "episode.mp4", c["frames"], 20)
    validate_video(d / "episode.mp4", 41, 20)
    np.savez_compressed(d / "observables.npz", **b)
    np.savez_compressed(
        d / "trajectory.npz",
        timestamps=np.arange(41) / 20,
        **{
            k: c[k]
            for k in (
                "actions",
                "proposed_actions",
                "success",
                "rewards",
                "terminated",
                "truncated",
            )
        },
    )
    write_json(
        d / "extension.json",
        dict(
            native_receipt_sha256=digest(stage / "receipt.json"),
            episode_id=row["episode_id"],
            noise_std=row["noise_std"],
            native_frame=row["steps"],
            boundary_rgb_sha256=sha(c["frames"][0]),
            frames=41,
            steps=40,
            fps=20,
            sampling_noise_sha256=c["sampling_noise_sha256"],
            video_sha256=digest(d / "episode.mp4"),
            trajectory_sha256=digest(d / "trajectory.npz"),
            observables_sha256=digest(d / "observables.npz"),
        ),
    )


def collect(args, plan):
    from .collection_runtime import LiberoRuntime

    suite, tid, language, _ = TASKS[args.task]
    rt = LiberoRuntime(plan, args.output, tid)
    try:
        if language not in rt.task.lower() or rt.num_init_states < 10:
            raise ValueError(rt.task)
        for scene in args.scenes:
            idx = int(np.linspace(0, rt.num_init_states - 1, 10, dtype=int)[scene])
            seed = 912000 + 100 * tid + scene
            directory = args.output / args.task / f"scene-{scene:04d}"
            directory.mkdir(parents=True, exist_ok=True)
            reference = None
            for attempt in range(1 if args.smoke else 3):
                target = directory / f"attempt-{attempt}"
                noise = 10 * seed + attempt
                if target.exists():
                    row = json.loads((target / "receipt.json").read_text())
                    if row["plan_sha256"] != plan.sha256 or any(
                        digest(target / f) != row[k + "_sha256"]
                        for f, k in [
                            ("episode.mp4", "video"),
                            ("trajectory.npz", "trajectory"),
                            ("observables.npz", "observables"),
                        ]
                    ):
                        raise ValueError(target)
                    ext = target / "continuation"
                    if ext.exists() != row["ever_success"]:
                        raise ValueError("extension coverage")
                    if ext.exists():
                        manifest = json.loads((ext / "extension.json").read_text())
                        if manifest["native_receipt_sha256"] != digest(
                            target / "receipt.json"
                        ) or any(
                            digest(ext / f) != manifest[k + "_sha256"]
                            for f, k in [
                                ("episode.mp4", "video"),
                                ("trajectory.npz", "trajectory"),
                                ("observables.npz", "observables"),
                            ]
                        ):
                            raise ValueError("corrupt continuation")
                else:
                    result = rt.run(
                        seed,
                        "action_noise" if attempt else "none",
                        0,
                        noise_seed=noise,
                        sampling_scale=1.0,
                        native_index=idx,
                        continuation_steps=40,
                    )
                    a = result.pop("observables")
                    with tempfile.TemporaryDirectory(dir=directory) as tmp:
                        path = Path(tmp) / "observables.npz"
                        np.savez_compressed(path, **a)
                        identity = dict(
                            episode_id=f"{args.task}-scene-{scene:04d}-attempt-{attempt}",
                            scene_id=scene,
                            attempt=attempt,
                            suite=suite,
                            task_id=tid,
                            language=rt.task,
                            seed=seed,
                            noise_seed=noise,
                            noise_std=0.05 if attempt else 0,
                            init_state=rt.init_state_index(idx),
                            provenance={
                                **rt.provenance,
                                "init_states": "explicit benchmark index before each native reset",
                            },
                            gpu=args.gpu,
                            observables_sha256=digest(path),
                            initial_frame_sha256=sha(result["frames"][0]),
                            initial_state_sha256=sha(
                                np.r_[
                                    a["qpos"][0],
                                    a["qvel"][0],
                                    a["target_pos"][0],
                                    a["target_rot"][0].ravel(),
                                ]
                            ),
                            sampling_noise_sha256=result.pop("sampling_noise_sha256"),
                            observer_seconds=result.pop("observer_seconds"),
                        )
                        stage = Path(tmp) / "episode"
                        row = save_episode(stage, result, identity, plan)
                        path.rename(stage / path.name)
                        if not np.array_equal(
                            result["actions"][:, 6], result["proposed_actions"][:, 6]
                        ):
                            raise ValueError("gripper changed")
                        if row["ever_success"]:
                            save_extension(stage, result, a, row)
                        stage.rename(target)
                if reference is None:
                    reference = row
                n = min(len(r["sampling_noise_sha256"]) for r in (row, reference))
                if (
                    not n
                    or any(
                        row[k] != reference[k]
                        for k in ("initial_frame_sha256", "initial_state_sha256")
                    )
                    or row["sampling_noise_sha256"][:n]
                    != reference["sampling_noise_sha256"][:n]
                ):
                    raise ValueError("unpaired reset or draws")
                print(row["episode_id"], row["steps"], row["stop_reason"], flush=True)
    finally:
        rt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", required=True)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--scenes", type=int, nargs="+", choices=range(10), required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    pins = CollectionPlan.read(
        Path(__file__).resolve().parents[3] / "configs/video/libero-collection.json"
    )
    suite = TASKS[args.task][0]
    plan = SimpleNamespace(
        suite=suite,
        policy_id=pins.policy_id,
        policy_revision=pins.policy_revision,
        assets_revision=pins.assets_revision,
        fps=20,
        max_steps=300 if suite == "libero_goal" else 520,
        noise_std=0.05,
        protocol="paired-native-v3",
        task=args.task,
        smoke=args.smoke,
    )
    plan.sha256 = hashlib.sha256(
        json.dumps(vars(plan), sort_keys=True).encode()
    ).hexdigest()
    with_gpu(args, plan, collect)


if __name__ == "__main__":
    main()
