"""Collect independent seeded Task 3 scenes with five paired attempts each."""

import argparse
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
import tempfile
import time

import numpy as np

from .collection import CollectionPlan, digest, save_episode, write_json


@dataclass(frozen=True)
class Plan:
    low: float
    moderate: float
    pilot: bool
    policy_id: str
    policy_revision: str
    assets_revision: str
    suite: str = "libero_10"
    fps: int = 20
    max_steps: int = 520

    def __post_init__(self):
        if not 0 < self.low < self.moderate or not math.isfinite(self.moderate):
            raise ValueError("require finite 0 < low < moderate")

    @property
    def sha256(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()

    def attempts(self, scene):
        if not 0 <= scene < 200:
            raise ValueError("scene must be in [0,199]")
        split = "train" if scene < 140 else "validation" if scene < 170 else "test"
        namespace = "task3-pilot" if self.pilot else "task3"
        base = (900000 if self.pilot else 800000) + scene * 100
        for attempt, std in enumerate((0., self.low, self.low, self.moderate, self.moderate)):
            yield {
                "episode_id": f"{namespace}/scene-{scene:04d}/attempt-{attempt}",
                "scene_id": scene, "task_id": 3, "attempt": attempt,
                "split": "pilot" if self.pilot else split,
                "scene_seed": base, "seed": base + 1 + attempt,
                "noise_seed": base + 11 + attempt, "noise_std": std,
                "intervention": "action_noise" if std else "none",
                "intervention_start_step": 0 if std else None,
            }


@dataclass(frozen=True)
class DiversityPlan:
    qualification: bool
    policy_id: str
    policy_revision: str
    assets_revision: str
    suite: str = "libero_10"
    fps: int = 20
    max_steps: int = 520

    @property
    def sha256(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()

    def attempts(self, scene):
        if not 0 <= scene < 60:
            raise ValueError("diversity scene must be in [0,59]")
        bounds = ("original", "moderate", "aggressive")[scene // 20]
        base = (1100000 if self.qualification else 1000000) + scene * 100
        scales = [.5, 1., 1., 1.5, 2.]
        namespace = "task3-diversity"
        if self.qualification:
            scales.append(None)
            namespace += "-qualification"
        for attempt, scale in enumerate(scales):
            yield dict(episode_id=f"{namespace}/scene-{scene:04d}/attempt-{attempt}",
                       scene_id=scene, task_id=3, attempt=attempt, split="pilot", bounds=bounds,
                       scene_seed=base, seed=base + (2 if attempt == 2 else 1),
                       noise_seed=base + 10, noise_std=0., sampling_scale=scale,
                       intervention="none", intervention_start_step=None)


@dataclass(frozen=True)
class ModeratePlan:
    policy_id: str
    policy_revision: str
    assets_revision: str
    suite: str = "libero_10"
    fps: int = 20
    max_steps: int = 520
    campaign: str = "task3-moderate"

    @property
    def sha256(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()

    def attempts(self, scene):
        if not 0 <= scene < 200:
            raise ValueError("moderate scene must be in [0,199]")
        split = "train" if scene < 140 else "val" if scene < 170 else "test"
        base = 2000000 + scene * 100
        for attempt in range(5):
            yield dict(episode_id=f"{self.campaign}/scene-{scene:04d}/attempt-{attempt}",
                       scene_id=scene, task_id=3, attempt=attempt, split=split, bounds="moderate",
                       scene_seed=base, seed=base + attempt + 1,
                       noise_seed=base + 11 + attempt, noise_std=0., sampling_scale=1.,
                       intervention="none", intervention_start_step=None)


@dataclass(frozen=True)
class ExtraPlan(ModeratePlan):
    campaign: str = "task3-moderate-extra"

    def attempts(self, scene):
        if not 200 <= scene < 340:
            raise ValueError("extra training scene must be in [200,339]")
        base = 3000000 + 100*scene
        for row in super().attempts(scene-200):
            i = row["attempt"]
            yield dict(row, episode_id=f"{self.campaign}/scene-{scene:04d}/attempt-{i}",
                       scene_id=scene, split="train", scene_seed=base, seed=base+i+1,
                       noise_seed=base+i+11)


def collect_scene(root, plan, scene, runtime):
    directory = root / f"scene-{scene:04d}"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = directory / "initial_state.npy"
        snapshot = directory / "snapshot.npz"
        for identity in plan.attempts(scene):
            target = directory / f"attempt-{identity['attempt']}"
            identity.update(task=runtime.task, task_bddl_sha256=runtime.task_bddl_sha256,
                            gripper_mode="preserve")
            if target.exists():
                row = json.loads((target / "receipt.json").read_text())
                expected = dict(identity, plan_sha256=plan.sha256, scene_sha256=digest(state_path),
                                snapshot_sha256=digest(snapshot), video_sha256=digest(target / "episode.mp4"),
                                trajectory_sha256=digest(target / "trajectory.npz"))
                if "bounds" in identity:
                    expected.update(observables_sha256=digest(target / "observables.npz"),
                                    placement_sha256=digest(directory / "scene.json"))
                if any(row.get(k) != v for k, v in expected.items()):
                    raise ValueError(f"incompatible or damaged attempt {target}")
                continue
            start = time.monotonic()
            options = {}
            if "bounds" in identity:
                options.update(bounds=identity["bounds"], sampling_scale=identity["sampling_scale"])
            result = runtime.run(identity["seed"], identity["intervention"], 0,
                                 scene_seed=identity["scene_seed"], snapshot=snapshot, noise_seed=identity["noise_seed"],
                                 noise_std=identity["noise_std"], **options)
            state = result.pop("initial_state")
            frame_hash = hashlib.sha256(result["frames"][0].tobytes()).hexdigest()
            if isinstance(plan, ModeratePlan):
                reset = directory / "reset.npy"
                if not reset.exists():
                    temporary = directory / ".reset.npy"
                    np.save(temporary, result["frames"][0], allow_pickle=False)
                    temporary.replace(reset)
                if not np.array_equal(np.load(reset, allow_pickle=False), result["frames"][0]):
                    raise RuntimeError(f"raw reset mismatch in {directory}")
            if target.name != "attempt-0":
                first = json.loads((directory / "attempt-0/receipt.json").read_text())
                if frame_hash != first["initial_frame_sha256"]:
                    raise RuntimeError(f"initial image mismatch in {directory}")
            identity["initial_frame_sha256"] = frame_hash
            with tempfile.TemporaryDirectory(dir=directory) as staging:
                staging = Path(staging)
                if state_path.exists():
                    if not np.array_equal(np.load(state_path, allow_pickle=False), state):
                        raise RuntimeError(f"scene reset mismatch in {directory}")
                else:
                    np.save(staging / state_path.name, state, allow_pickle=False)
                    (staging / state_path.name).replace(state_path)
                identity.update(scene_sha256=digest(state_path), snapshot_sha256=digest(snapshot),
                                rollout_wall_seconds=time.monotonic() - start,
                                provenance=runtime.provenance)
                if "bounds" in identity:
                    diagnostics = staging / "observables.npz"
                    np.savez_compressed(diagnostics, **result.pop("observables"))
                    identity.update(observables_sha256=digest(diagnostics),
                                    observables_bytes=diagnostics.stat().st_size,
                                    observer_seconds=result.pop("observer_seconds"),
                                    placement_sha256=digest(directory / "scene.json"),
                                    sampling_noise_sha256=result.pop("sampling_noise_sha256", []))
                row = save_episode(staging / "episode", result, identity, plan)
                if "bounds" in identity:
                    diagnostics.replace(staging / "episode/observables.npz")
                (staging / "episode").rename(target)
            print(row["episode_id"], row["stop_reason"], row["steps"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["collect"])
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", type=int, nargs="+", required=True)
    parser.add_argument("--low-noise", type=float)
    parser.add_argument("--moderate-noise", type=float)
    parser.add_argument("--diversity", choices=["qualification", "pilot"])
    parser.add_argument("--extra-training", action="store_true")
    parser.add_argument("--moderate-production", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    valid = range(200,340) if args.extra_training else range(200)
    if len(set(args.scenes)) != len(args.scenes) or any(i not in valid for i in args.scenes):
        parser.error(f"provide distinct scenes in {valid}")
    pins = CollectionPlan.read(Path(__file__).resolve().parents[3] / "configs/video/libero-collection.json")
    if args.moderate_production and args.extra_training:
        parser.error("choose exactly one campaign")
    if args.moderate_production or args.extra_training:
        if args.diversity or args.pilot or args.low_noise is not None or args.moderate_noise is not None:
            parser.error("moderate production is a separate fixed protocol")
        plan = (ExtraPlan if args.extra_training else ModeratePlan)(pins.policy_id, pins.policy_revision, pins.assets_revision)
    elif args.diversity:
        if args.pilot or args.low_noise is not None or args.moderate_noise is not None or max(args.scenes) >= 60:
            parser.error("diversity requires scenes 0–59 and no legacy options")
        plan = DiversityPlan(args.diversity == "qualification", pins.policy_id,
                             pins.policy_revision, pins.assets_revision)
    else:
        if args.low_noise is None or args.moderate_noise is None:
            parser.error("legacy collection requires --low-noise and --moderate-noise")
        plan = Plan(args.low_noise, args.moderate_noise, args.pilot, pins.policy_id,
                    pins.policy_revision, pins.assets_revision)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".plan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = args.output / "plan.json"
        if path.exists() and json.loads(path.read_text()) != asdict(plan):
            raise ValueError("output already contains a different plan")
        write_json(path, asdict(plan))

    with_gpu(args, plan, collect)


def with_gpu(args, plan, collect):
    from .collection_parallel import _gpu_environment, _gpu_status, _lease, _verify_device

    index = int(subprocess.check_output(
        ["nvidia-smi", "-i", args.gpu, "--query-gpu=index", "--format=csv,noheader"], text=True))
    leases = Path.home() / ".local/share/cv_final_project/gpu-leases"
    leases.mkdir(parents=True, exist_ok=True)
    with _lease(leases / f"{args.gpu}.lock"), _lease(Path(f"/run/lock/cv-final-project-{args.gpu}.lock")):
        uuid, memory, utilization = _gpu_status(index)
        processes = subprocess.check_output(
            ["nvidia-smi", "-i", uuid, "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
        if uuid != args.gpu or memory > 64 or utilization or processes.strip():
            raise RuntimeError(f"GPU {index} changed identity or is busy")
        environment = _gpu_environment(index)
        for key in ("LIBERO_CONFIG_PATH", "CV_LIBERO_ASSETS_PATH"):
            os.environ.pop(key, None)
        os.environ.update(environment)
        _verify_device(index, uuid)
        collect(args, plan)


def collect(args, plan):
    from .collection_runtime import LiberoRuntime

    runtime = LiberoRuntime(plan, args.output, 3, random_scenes=True)
    try:
        for scene in args.scenes:
            collect_scene(args.output, plan, scene, runtime)
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
