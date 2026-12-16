"""Capture exact initial RGB and state on FC2 without executing policy actions."""

import argparse
import json
from pathlib import Path
import shutil
import socket
import subprocess
from types import SimpleNamespace

import numpy as np

from .bottle_data import expected_identity, make_plan, outcomes
from .bottle_scenes import sample_scene
from .collection import digest, write_json
from .collection_runtime import LiberoRuntime
from .task3 import with_gpu
from .three_pilot import Observer, sha

GPU = "GPU-8a91270a-7895-efc2-ee25-18d4439e055e"
SCENE = 1006
ARCHIVE = "failed-collect-8.vCXgVz"
SNAPSHOT_SHA = "769558d15694e4c89de764682617be70102b97c5fff964a018ee5284b21d9c23"
SCENE_SHA = "0e409e4c08cde29073f21acaa970c500ab1bdc8fc26426d046114582c286b437"
PLAN_SHA = "5e58bae438cedfdb6d04028c93dc04e73b5a357cc91eab118f13faca815314d7"
SERVER_LOCK = "213c96482edd8416986a445f6a25c7fb4c19b295c3c379640057b86f7db9e8e9"
PHYSICAL = ("qpos", "qvel", "target_pos", "target_rot")


class CapturedReset(Exception):
    def __init__(self, arrays):
        super().__init__("stopped at the first canonical RGB observation")
        self.arrays = arrays


class ResetOnlyRuntime(LiberoRuntime):
    def _frame(self, observation):
        rgb = super()._frame(observation)
        if rgb.shape != (256, 256, 3):
            raise ValueError("unexpected first RGB geometry")
        simulator = self.env._envs[0].unwrapped._env
        # Runtime.run has already initialized its observer at this boundary.
        # Read the same fields again without stepping or rendering.
        physical = Observer(simulator).rows[0]
        model = simulator.sim.model
        raise CapturedReset(dict(
            rgb=rgb, **{name: physical[name] for name in PHYSICAL},
            body_pos=model.body_pos.copy(), body_quat=model.body_quat.copy(),
        ))


def capture(runtime, identity, plan, snapshot):
    """Return the first RGB and state, using the production restore call."""
    try:
        runtime.run(
            identity["seed"], "action_noise" if identity["noise_std"] else "none", 0,
            scene_seed=identity["scene_seed"], snapshot=snapshot,
            scene_sampler=sample_scene, native_index=plan.anchor,
            noise_seed=identity["noise_seed"], noise_std=identity["noise_std"],
            sampling_scale=1., post_native=outcomes.stop_after_native,
        )
    except CapturedReset as stopped:
        return stopped.arrays
    raise RuntimeError("the reset capture boundary was not reached")


def physical_sha256(arrays):
    return sha(np.r_[arrays["qpos"], arrays["qvel"], arrays["target_pos"],
                     arrays["target_rot"].ravel()])


def signatures(arrays):
    return dict(initial_frame_sha256=sha(arrays["rgb"]),
                initial_state_sha256=physical_sha256(arrays))


def summarize_difference(left, right):
    if left.dtype != right.dtype or left.shape != right.shape:
        raise ValueError("capture dtype or shape changed between attempts")
    # Compare bytes even when numeric values compare equal, e.g. signed zero.
    shape = (*left.shape, left.dtype.itemsize)
    before = np.ascontiguousarray(left).view(np.uint8).reshape(shape)
    after = np.ascontiguousarray(right).view(np.uint8).reshape(shape)
    changed = np.any(before != after, axis=-1)
    return dict(equal=not bool(changed.any()), changed_elements=int(changed.sum()),
                first_changed=np.argwhere(changed)[0].tolist() if changed.any() else None,
                max_abs_delta=float(np.max(np.abs(left.astype(np.float64) - right))))


def read_archive(archive, plan):
    if (plan.sha256 != PLAN_SHA or digest(archive / "initial.npz") != SNAPSHOT_SHA
            or digest(archive / "scene.json") != SCENE_SHA):
        raise ValueError("unexpected incident snapshot, scene report, or rollout plan")
    historical = []
    for attempt in range(3):
        directory = archive / f"attempt-{attempt}"
        row = json.loads((directory / "receipt.json").read_text())
        if (any(row[key] != value for key, value in expected_identity(plan, SCENE, attempt).items())
                or row["gpu"] != GPU or row["initial_snapshot_sha256"] != SNAPSHOT_SHA
                or row["scene_report_sha256"] != SCENE_SHA
                or digest(directory / "observables.npz") != row["observables_sha256"]):
            raise ValueError(f"archived reference receipt differs: {directory}")
        with np.load(directory / "observables.npz", allow_pickle=False) as source:
            fields = {name: source[name][0] for name in PHYSICAL}
        pair = {key: row[key] for key in ("initial_frame_sha256", "initial_state_sha256")}
        if physical_sha256(fields) != pair["initial_state_sha256"]:
            raise ValueError("archive state does not recreate its exact digest")
        historical.append((pair, fields))
    if any(pair != historical[0][0] for pair, _ in historical[1:]):
        raise ValueError("archived reference attempts differ")
    return historical[0]


def run(args, plan, reference):
    # Called only after the shared CUDA UUID/EGL checks, under both GPU locks.
    index = subprocess.check_output(
        ["nvidia-smi", "-i", GPU, "--query-gpu=index", "--format=csv,noheader"], text=True,
    ).strip()
    if index != "2":
        raise ValueError(f"FC2 changed physical index: {index}")
    action = subprocess.check_output(["nvidia-smi", "-i", GPU, "-q"], text=True)
    recovery = [line.split(":", 1)[1].strip() for line in action.splitlines()
                if line.strip().startswith("GPU Recovery Action")]
    if recovery != ["None"]:
        raise ValueError(f"FC2 recovery action is not clear: {recovery}")
    expected, historical_fields = reference
    args.output.mkdir()
    snapshot = args.output / "initial.npz"
    shutil.copyfile(args.archive / "initial.npz", snapshot)
    if digest(snapshot) != SNAPSHOT_SHA:
        raise ValueError("copied snapshot hash differs")
    write_json(args.output / "inputs.json", dict(
        source=args.source, archive=str(args.archive), historical=expected,
        snapshot_sha256=SNAPSHOT_SHA, plan_sha256=plan.sha256, gpu=GPU,
    ))
    runtime = ResetOnlyRuntime(plan, args.output, plan.task_id)
    first = None
    comparisons = []
    try:
        write_json(args.output / "runtime.json", runtime.provenance)
        for attempt in range(len(plan.noise_sds)):
            if digest(snapshot) != SNAPSHOT_SHA:
                raise ValueError("diagnostic snapshot changed during replay")
            identity = expected_identity(plan, SCENE, attempt)
            arrays = capture(runtime, identity, plan, snapshot)
            raw = args.output / f"attempt-{attempt}.npz"
            with raw.open("xb") as stream:
                np.savez(stream, **arrays)
            if not all(np.isfinite(value).all() for value in arrays.values()):
                raise ValueError(f"nonfinite capture preserved in {raw}")
            if first is None:
                first = arrays
            pair = signatures(arrays)
            record = dict(
                identity=identity, signatures=pair, payload_sha256=digest(raw),
                matches_history={key: value == expected[key] for key, value in pair.items()},
                differences_from_first={name: summarize_difference(first[name], value)
                                        for name, value in arrays.items()},
                physical_differences_from_history={
                    name: summarize_difference(historical_fields[name], arrays[name])
                    for name in PHYSICAL
                },
            )
            write_json(raw.with_suffix(".json"), record)
            comparisons.append(record)
        if digest(snapshot) != SNAPSHOT_SHA:
            raise ValueError("diagnostic snapshot changed during replay")
        write_json(args.output / "complete.json", dict(
            captured_attempts=len(comparisons), attempts=comparisons,
            all_match_historical=all(all(row["matches_history"].values()) for row in comparisons),
        ))
    finally:
        runtime.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("source")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[3]
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip()
    if head != args.source or dirty or digest(repo / "server/uv.lock") != SERVER_LOCK:
        parser.error("the diagnostic source and server lock must match the reviewed clean checkout")
    if socket.gethostname().split(".")[0] != "floodcity":
        parser.error("the diagnostic only admits Floodcity")
    base = (Path.home() / "cv-bottle-expansion" / "outputs").resolve(strict=True)
    args.archive = args.archive.resolve(strict=True)
    args.output = args.output.absolute()
    if (args.archive != base / ARCHIVE / "part-06" / "scene-1006"
            or args.output.parent.resolve(strict=True) != base
            or not args.output.name.startswith("diagnostic-fc2-reset-")
            or args.output.exists() or args.output.is_symlink()):
        parser.error("expected the pinned incident archive and a fresh diagnostic sibling of v1")
    plan = make_plan(False, scene_count=3580)
    reference = read_archive(args.archive, plan)
    with_gpu(SimpleNamespace(gpu=GPU), plan, lambda _, plan: run(args, plan, reference))


if __name__ == "__main__":
    main()
