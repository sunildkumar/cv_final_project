"""Audit complete matched Task 3 pilot or its scene-40 qualification."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from .task3 import DiversityPlan, ExtraPlan, ModeratePlan, digest
from .task3_scenes import propose
from .task3_observables import validate_observables


def require(condition, path):
    if not condition:
        raise ValueError(f"failed audit at {path}")


def audit(root, qualification=False, prior=(), extra=0):
    moderate = bool(prior)
    previous = set()
    for directory in prior:
        receipts = list(directory.glob("scene-*/attempt-*/receipt.json"))
        require(receipts, directory)
        for receipt in receipts:
            # Read only identity fields. Never evaluate prior outcomes or read video payloads.
            if extra:
                fields = ("scene_seed", "seed", "scene_sha256", "initial_frame_sha256")
                identity = {}
                with receipt.open() as stream:
                    for line in stream:
                        if line.startswith(tuple(f'  "{k}":' for k in fields)):
                            identity.update(json.loads("{"+line.strip().rstrip(",")+"}"))
                require(set(fields[:3]) <= identity.keys(), receipt)
                previous.update(identity.values())
                continue
            row = json.loads(receipt.read_text())
            previous.update(row.get(k) for k in ("scene_seed", "seed", "scene_sha256", "initial_frame_sha256"))
    if extra:
        print("prior distinct SHA-256 fingerprints", sum(isinstance(v,str) and len(v)==64 for v in previous))
    seen, outcomes = set(), Counter()
    scenes = [40] if qualification else range(60)
    config = json.loads((root / "plan.json").read_text())
    if moderate:
        require(not qualification, root)
        scenes = range(200,200+extra) if extra else range(200)
        schedule = (ExtraPlan if extra else ModeratePlan)(**config)
    else:
        schedule = DiversityPlan(**config)
        require(schedule.qualification == qualification, root)
    images, plans = set(), set()
    successes = 0
    for scene in scenes:
        folder = root / f"scene-{scene:04d}"
        placement = json.loads((folder / "scene.json").read_text())
        expected = next(schedule.attempts(scene))
        bounds, seed = expected["bounds"], expected["scene_seed"]
        require(placement["bounds"] == bounds and placement["scene_seed"] == seed, folder)
        for index, rejected in enumerate(placement["rejected"]):
            require(bool(rejected["reason"]) and rejected == dict(
                propose(bounds, seed, index), reason=rejected["reason"]), folder)
        require(placement["accepted"] == propose(bounds, seed, len(placement["rejected"])), folder)
        draws, actions, frames = [], [], set()
        for identity in schedule.attempts(scene):
            path = folder / f"attempt-{identity['attempt']}"
            row = json.loads((path / "receipt.json").read_text())
            require(all(row[k] == v for k, v in identity.items()), path)
            if moderate:
                require(not previous.intersection(row[k] for k in (
                    "scene_seed", "seed", "scene_sha256", "initial_frame_sha256")), path)
                reset = np.load(folder / "reset.npy", allow_pickle=False)
                require(hashlib.sha256(reset.tobytes()).hexdigest() == row["initial_frame_sha256"], path)
                require(row["seed"] not in seen and row["sampling_noise_sha256"], path)
                first = row["sampling_noise_sha256"][0]
                require(first not in seen, path)
                seen.update((first, row["seed"]))
                outcomes[row["split"], row["stop_reason"]] += 1
            plans.add(row["plan_sha256"])
            frames.add(row["initial_frame_sha256"])
            draws.append(row["sampling_noise_sha256"])
            for key, filename in dict(scene="../initial_state.npy", snapshot="../snapshot.npz",
                                      placement="../scene.json", video="episode.mp4",
                                      trajectory="trajectory.npz", observables="observables.npz").items():
                require(digest(path / filename) == row[key + "_sha256"], path / filename)
            with np.load(path / "trajectory.npz") as t, np.load(path / "observables.npz") as obs:
                success = t["success"]
                validate_observables(obs, success)
                require(np.array_equal(t["actions"], t["proposed_actions"]), path)
                actions.append(t["actions"])
                require(row["fps"] == 20 and row["frames"] == len(success)+1
                        and row["ever_success"] == bool(success[-1]) and not success[:-1].any()
                        and (success[-1] or len(success) == 520), path)
                require(row["first_success_frame"] == (len(success) if success[-1] else None), path)
                require(row["stop_reason"] == ("success" if success[-1] else "environment_time_limit"), path)
                successes += int(success[-1])
        require(len(frames) == 1 and not images.intersection(frames), folder)
        images.update(frames)
        if moderate:
            continue
        require(all(draws[:5]) and draws[2][0] != draws[1][0], folder)
        for i in (0, 3, 4):
            n = min(len(draws[i]), len(draws[1]))
            require(draws[i][:n] == draws[1][:n], folder)
        if qualification:
            np.testing.assert_allclose(actions[1][0], actions[5][0], atol=1e-5, rtol=1e-5)
            print("native trajectory identical", np.array_equal(actions[1], actions[5]))
    count = sum(len(list((root/f"scene-{i:04d}").glob("attempt-*/receipt.json"))) for i in scenes) if extra else len(list(root.glob("scene-*/attempt-*/receipt.json")))
    require(plans == {schedule.sha256} and count == (5*extra if extra else 1000 if moderate else 6 if qualification else 300), root)
    if moderate:
        print(outcomes)
    print(len(images), "unique scenes,", count, "episodes,", successes, "successes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--qualification", action="store_true")
    parser.add_argument("--moderate-prior", type=Path, nargs="+", default=[])
    args = parser.parse_args()
    audit(args.root, args.qualification, args.moderate_prior)
