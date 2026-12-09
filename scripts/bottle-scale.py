"""Run or seal one pre-declared shard of Goal 2 scale-v1."""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np

from audit_bottle_geometry import verify as verify_raw
from cv_final_project.video import bottle_data as bottle
from cv_final_project.video.collection import digest, write_json
from cv_final_project.video.three_pilot import sha
from cv_final_project.video.task3 import with_gpu

REPO = Path(__file__).resolve().parents[1]
PLAN_FILE = REPO / "docs/experiments/goal2-bottle-scale-plan.json"


def read(path):
    return json.loads(path.read_text())


def manifest_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def list_parts(config, split, worker):
    start, end, workers, width = config["allocation"][split]
    if worker not in workers:
        raise ValueError(f"worker {worker} has no {split} assignment")
    scenes = list(range(start + workers.index(worker), end, len(workers)))
    return [scenes[i:i + width] for i in range(0, len(scenes), width)]


def reset_identity(scene_dir, row):
    """Recompute the first realized state and compare to the physical snapshot."""
    with np.load(scene_dir / "attempt-0/observables.npz") as a, \
            np.load(scene_dir / "initial.npz") as snapshot:
        qpos, qvel = a["qpos"][0], a["qvel"][0]
        state = snapshot["state"]
        if (state.ndim != 1 or len(state) < 1 + len(qpos) + len(qvel)
                or not np.array_equal(state[1:1 + len(qpos)], qpos)
                or not np.array_equal(state[1 + len(qpos):1 + len(qpos) + len(qvel)], qvel)):
            raise ValueError(f"reset snapshot differs from first realized state in {scene_dir}")
        observed = sha(np.r_[qpos, qvel, a["target_pos"][0], a["target_rot"][0].ravel()])
        if observed != row["initial_state_sha256"]:
            raise ValueError(f"realized state differs from receipt in {scene_dir}")
        physical = [snapshot[k].astype("<f8", copy=True) for k in ("state", "body_pos", "body_quat")]
        physical[0] = physical[0][1:]  # Elapsed time is irrelevant to physical reset identity.
        for x in physical:
            if not np.isfinite(x).all():
                raise ValueError(f"nonfinite reset in {scene_dir}")
            x[x == 0] = 0
        return observed, sha(np.concatenate([x.ravel() for x in physical]))


def verify_proposals(path, seed, config):
    proposal = read(path)
    if proposal["scene_seed"] != seed:
        raise ValueError(f"proposal seed mismatch at {path}")
    for i, p in enumerate([*proposal["rejected"], proposal["accepted"]]):
        rng = np.random.default_rng([seed, i])
        if p["candidate"] != i or i >= 100:
            raise ValueError(f"invalid proposal order at {path}")
        for name, bound in config["free_delta"].items():
            if not np.array_equal(p["free_delta"][name], rng.uniform(-bound, bound, 2)):
                raise ValueError(f"free object perturbation mismatch at {path}")
        if (not np.array_equal(p["cabinet_delta"], rng.uniform(-.022, .022, 2))
                or not np.array_equal(p["arm_delta"], rng.uniform(-.035, .035, 7))):
            raise ValueError(f"cabinet or arm perturbation mismatch at {path}")
    return len(proposal["rejected"])


def verify_separation(seals):
    for key in ("group_ids", "scene_seeds", "initial_state_sha256s", "physical_reset_sha256s"):
        seen = set()
        for seal in seals:
            values = seal[key]
            if len(set(values)) != len(values) or seen.intersection(values):
                raise ValueError(f"duplicate {key}")
            seen.update(values)


def references(root, original, config):
    path = root / "reference.json"
    expected = config["reference_manifests"]
    if path.exists():
        ref = read(path)
        if ref["manifests"] != expected:
            raise ValueError("original reference pins differ")
        return ref
    rows = {}
    for relpath, hash_value in expected.items():
        manifest = original / relpath
        if digest(manifest) != hash_value:
            raise ValueError(f"original manifest bytes changed at {manifest}")
        for row in manifest_rows(manifest):
            if row["attempt"] != 0:
                continue
            key = row["group_id"]
            scene_dir = (manifest.parent / row["video_path"]).parents[1]
            identity = reset_identity(scene_dir, row)
            if key in rows and rows[key] != (row["scene_seed"], *identity):
                raise ValueError(f"prior qualification hardware reset differs for {key}")
            rows[key] = (row["scene_seed"], *identity)
    if len(rows) != 203:
        raise ValueError("wrong number of original and qualification references")
    ref = dict(manifests=expected, group_ids=sorted(rows), scene_seeds=[v[0] for v in rows.values()],
               initial_state_sha256s=[v[1] for v in rows.values()],
               physical_reset_sha256s=[v[2] for v in rows.values()])
    verify_separation([ref])
    write_json(path, ref)
    return ref


def outcome_counts(rows):
    statuses = Counter(r["label_status"] for r in rows)
    eligible = [r for r in rows if r["release_frame"] is not None and r["release_frame"] >= 55
                and r["upright_supported_at_2s"] is not None]
    return dict(attempts=len(rows), starts=len({r["group_id"] for r in rows}),
                native_success=sum(r["native_success"] for r in rows), statuses=statuses,
                eligible=len(eligible), eligible_stable=sum(r["upright_supported_at_2s"] for r in eligible))


def seal_shard(root, original, shard, plan, config, split, worker, part, scenes, source):
    directory = shard / f"part-{part:02d}"
    directory.mkdir(exist_ok=True)
    manifest = directory / "manifest.jsonl"
    seal = directory / "seal.json"
    if seal.exists():
        if digest(manifest) != read(seal)["manifest_sha256"]:
            raise ValueError(f"sealed manifest changed at {directory}")
        raise ValueError(f"shard already sealed at {directory}")
    gpu = config["workers"][worker]["uuid"]
    for scene in scenes:
        name = f"scene-{scene:04d}"
        target = directory / name
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=directory) as temporary:
                staging = Path(temporary) / name
                staging.mkdir()
                for file in ("initial.npz", "scene.json"):
                    os.link(shard / name / file, staging / file)
                for attempt in range(len(plan.noise_sds)):
                    episode = f"attempt-{attempt}"
                    shutil.copytree(shard / name / episode, staging / episode, copy_function=os.link)
                staging.rename(target)
        if target.is_symlink() or not target.is_dir():
            raise ValueError(f"scene path is not a directory inside the part at {target}")
    bottle.audit(directory, plan, scenes=scenes)
    rows = manifest_rows(manifest)
    if [(r["scene_id"], r["attempt"]) for r in rows] != [
            (scene, i) for scene in scenes for i in range(len(plan.noise_sds))]:
        raise ValueError(f"wrong scene or attempt inventory at {directory}")
    resets = []
    rejected = 0
    for row in rows:
        if (row["gpu"] != gpu or row["provenance"]["git_commit"] != source
                or row["provenance"]["server_lock_sha256"] != config["server_uv_lock_sha256"]):
            raise ValueError(f"rollout provenance differs for {row['episode_id']}")
        episode = (directory / row["video_path"]).parent
        with np.load(episode / "observables.npz") as a, np.load(episode / "full-trajectory.npz") as t:
            realized = sha(np.r_[a["qpos"][0], a["qvel"][0], a["target_pos"][0], a["target_rot"][0].ravel()])
            if realized != row["initial_state_sha256"]:
                raise ValueError(f"reset hash differs for {row['episode_id']}")
            verify_raw(row, a, t)
        if row["attempt"] == 0:
            resets.append(reset_identity(episode.parent, row))
            rejected += verify_proposals(episode.parent / "scene.json", row["scene_seed"], config)
    first_rows = rows[::len(plan.noise_sds)]
    record = dict(split=split, worker=worker, part=part, scenes=scenes, source=source, gpu=gpu,
                  plan_sha256=plan.sha256, dispatch_sha256=digest(PLAN_FILE),
                  manifest_sha256=digest(manifest), group_ids=[r["group_id"] for r in first_rows],
                  scene_seeds=[r["scene_seed"] for r in first_rows], attempts=len(rows),
                  initial_state_sha256s=[r[0] for r in resets], physical_reset_sha256s=[r[1] for r in resets],
                  rejected_proposals=rejected, counts=outcome_counts(rows))
    with (root / ".seal.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = [read(p) for p in sorted(root.glob("*/worker-*/part-*/seal.json"))]
        verify_separation([references(root, original, config), *existing, record])
        write_json(seal, record)
    print(f"sealed {manifest} {record['manifest_sha256']}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["collect", "seal"])
    p.add_argument("split", choices=["smoke", "train", "test"])
    p.add_argument("worker", type=int)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--original", required=True, type=Path)
    p.add_argument("--source", required=True)
    p.add_argument("--part", type=int)
    args = p.parse_args()
    config = read(PLAN_FILE)
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=REPO).strip()
    if source != args.source or digest(REPO / "server/uv.lock") != config["server_uv_lock_sha256"]:
        p.error("executed source or runtime lock differs from dispatch")
    parts = list_parts(config, args.split, args.worker)
    worker = config["workers"][args.worker]
    shard = args.root / args.split / f"worker-{args.worker}"
    plan = bottle.make_plan(False, scene_count=config["scene_count"])
    if args.mode == "collect":
        if args.part is not None or worker["host"] != socket.gethostname():
            p.error("collection runs the full worker assignment on its pinned host")
        if (shard / "collect.exit").exists() or any(shard.glob("lease-*.json")):
            p.error("existing collection admission or exit receipt requires reconciliation")
        shard.mkdir(parents=True, exist_ok=True)
        with_gpu(SimpleNamespace(gpu=worker["uuid"], output=shard, scenes=sum(parts, [])), plan, bottle.collect)
    else:
        if args.part is None or not 0 <= args.part < len(parts):
            p.error("seal requires a valid part index")
        seal_shard(args.root, args.original, shard, plan, config, args.split, args.worker,
                   args.part, parts[args.part], args.source)


if __name__ == "__main__":
    main()
