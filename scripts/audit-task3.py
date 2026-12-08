"""Validate finished paired scenes and summarize collection outcomes by noise level."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from cv_final_project.video.collection import digest, perturb_action
from cv_final_project.video.task3 import Plan


def audit(root, count, legacy_pilot=False):
    plan = Plan(**json.loads((root / "plan.json").read_text()))
    if legacy_pilot and not plan.pilot:
        raise ValueError("legacy clipping only applies to the original pilot")
    if not 1 <= count <= 200:
        raise ValueError("expected 1–200 scenes")
    if len(list(root.glob("scene-*/attempt-*/receipt.json"))) != count * 5:
        raise ValueError("unexpected number of receipts")
    outcomes = defaultdict(list)
    splits = defaultdict(Counter)
    scene_outcomes = defaultdict(set)
    images = set()
    hashes = set()
    for scene in range(count):
        directory = root / f"scene-{scene:04d}"
        state = digest(directory / "initial_state.npy")
        if state in hashes:
            raise ValueError(f"duplicate scene at {directory}")
        hashes.add(state)
        image = json.loads((directory / "attempt-0/receipt.json").read_text())["initial_frame_sha256"]
        if image in images:
            raise ValueError(f"duplicate initial image at {directory}")
        images.add(image)
        for identity in plan.attempts(scene):
            attempt = directory / f"attempt-{identity['attempt']}"
            row = json.loads((attempt / "receipt.json").read_text())
            trajectory = attempt / "trajectory.npz"
            expected = dict(identity, scene_sha256=state, initial_frame_sha256=image, plan_sha256=plan.sha256,
                            video_sha256=digest(attempt / "episode.mp4"),
                            trajectory_sha256=digest(trajectory))
            expected["snapshot_sha256"] = digest(directory / "snapshot.npz")
            if any(row.get(k) != v for k, v in expected.items()):
                raise ValueError(f"receipt mismatch at {attempt}")
            rng = np.random.default_rng(row["noise_seed"])
            with np.load(trajectory, allow_pickle=False) as data:
                proposed = data["proposed_actions"]
                actual = data["actions"]
                replay = np.concatenate([
                    perturb_action(a[None], mode=row["intervention"], step=i, start_step=0,
                                   noise_std=row["noise_std"], rng=rng, preserve_gripper=not legacy_pilot)
                    for i, a in enumerate(proposed)
                ])
                gripper = proposed[:, 6]
                if legacy_pilot and row["noise_std"]:
                    gripper = np.clip(gripper, -1, 1)
                if not np.array_equal(replay, actual) or not np.array_equal(gripper, actual[:, 6]):
                    raise ValueError(f"noise or gripper mismatch at {attempt}")
                if len(actual) != row["steps"] or len(actual) + 1 != row["frames"] or row["fps"] != plan.fps:
                    raise ValueError(f"frame geometry mismatch at {attempt}")
                success = np.flatnonzero(data["success"])
                first = int(success[0] + 1) if len(success) else None
                if first != row["first_success_frame"] or bool(first) != row["ever_success"]:
                    raise ValueError(f"outcome mismatch at {attempt}")
            outcomes[row["noise_std"]].append(first)
            scene_outcomes[scene].add(first is not None)
            totals = splits[row["split"]]
            totals["episodes"] += 1
            totals["successes"] += int(first is not None)
            # Complete non-overlapping 16-frame observations. Omit terminal
            # cutoffs. A success in the next three seconds resolves early.
            for cutoff in range(15, row["steps"], 16):
                horizon = cutoff + 3 * plan.fps
                if first is not None and first <= horizon:
                    totals["positive"] += 1
                elif horizon <= row["steps"]:
                    totals["negative"] += 1
                else:
                    totals["censored"] += 1
    for split, totals in splits.items():
        print(split, dict(totals))
    print("Mixed-outcome scenes:", sum(len(values) == 2 for values in scene_outcomes.values()))
    for std, frames in outcomes.items():
        times = [frame / plan.fps for frame in frames if frame is not None]
        print(f"sigma={std}: {len(times)}/{len(frames)} successes")
        if times:
            print("Completion time (s), min/median/max:", min(times), np.median(times), max(times))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--legacy-pilot", action="store_true", help="Replay gripper clipping in pilot revision 1e74ddb")
    args = parser.parse_args()
    audit(args.root, args.count, args.legacy_pilot)
