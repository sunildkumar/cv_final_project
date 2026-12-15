"""Collect and publish the additional Goal 2 scale3 development attempts."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
from types import SimpleNamespace

import numpy as np

from cv_final_project.video import bottle_data as bottle
from cv_final_project.video.collection import digest, write_json
from cv_final_project.video.task3 import with_gpu

REPO = Path(__file__).resolve().parents[1]
CONFIG_FILE = REPO / "docs/experiments/goal2-bottle-scale-plan.json"
SERVER_LOCK = "213c96482edd8416986a445f6a25c7fb4c19b295c3c379640057b86f7db9e8e9"
PROTOCOL = "goal2-bottle-scale3-v1"
FLEET = [(host, device) for host, devices in (
    ("bumbershoot1", range(4)), ("bumbershoot2", range(2)), ("floodcity", range(4))
) for device in devices]

# Load the existing sharder’s read-only geometry and reset audit helpers.
spec = importlib.util.spec_from_file_location("bottle_scale", REPO / "scripts/bottle-scale.py")
scale = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scale)


def membership():
    scenes = range(1000, 3570)
    ranked = sorted(scenes, key=lambda scene: sha256(
        f"{PROTOCOL}:goal2-scene-{scene:04d}".encode("ascii")
    ).digest())
    validation = set(ranked[:270])
    return {scene: "validation" if scene in validation else "train" for scene in scenes}


def batches(roles):
    """Distribute validation across the queue before any outcomes are observed."""
    train = [scene for scene, role in roles.items() if role == "train"]
    val = [scene for scene, role in roles.items() if role == "validation"]
    count = 80
    return [sorted(train[i::count] + val[i::count]) for i in range(count)]


def bind_campaign(root, source, roles):
    root.mkdir(parents=True, exist_ok=True)
    identity = dict(protocol=PROTOCOL, source=source, server_lock=SERVER_LOCK,
                    plan=bottle.make_plan(False, scene_count=3580).sha256,
                    roles={str(scene): role for scene, role in roles.items()},
                    batches=batches(roles))
    path = root / "campaign.json"
    # Initialization can race when several qualification sessions begin.
    import fcntl
    with (root / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if scale.read(path) != identity:
                raise ValueError("campaign source or membership differs")
        else:
            write_json(path, identity)
    return digest(path)


def audit_part(directory, plan, scenes, source, uuid, campaign):
    bottle.audit(directory, plan, scenes=scenes)
    manifest = directory / "manifest.jsonl"
    rows = scale.manifest_rows(manifest)
    if [(r["scene_id"], r["attempt"]) for r in rows] != [
            (scene, attempt) for scene in scenes for attempt in range(5)]:
        raise ValueError(f"incomplete or unexpected inventory at {directory}")
    resets = []
    rejected = 0
    config = scale.read(CONFIG_FILE)
    for row in rows:
        if (row["gpu"] != uuid or row["provenance"]["git_commit"] != source
                or row["provenance"]["server_lock_sha256"] != SERVER_LOCK):
            raise ValueError(f"rollout provenance differs for {row['episode_id']}")
        episode = (directory / row["video_path"]).parent
        with np.load(episode / "observables.npz") as a, np.load(episode / "full-trajectory.npz") as t:
            realized = scale.sha(np.r_[a["qpos"][0], a["qvel"][0],
                                        a["target_pos"][0], a["target_rot"][0].ravel()])
            if realized != row["initial_state_sha256"]:
                raise ValueError(f"realized reset differs for {row['episode_id']}")
            scale.verify_raw(row, a, t)
        if row["attempt"] == 0:
            resets.append(scale.reset_identity(episode.parent, row))
            rejected += scale.verify_proposals(episode.parent / "scene.json", row["scene_seed"], config)
    record = dict(campaign=campaign, source=source, uuid=uuid, scenes=scenes,
                  group_ids=[r["group_id"] for r in rows[::5]],
                  scene_seeds=[r["scene_seed"] for r in rows[::5]],
                  initial_state_sha256s=[x[0] for x in resets],
                  physical_reset_sha256s=[x[1] for x in resets],
                  manifest_sha256=digest(manifest), rejected_proposals=rejected,
                  counts=scale.outcome_counts(rows),
                  audit_and_payload_bytes=sum(p.stat().st_size for p in directory.rglob("*") if p.is_file()))
    scale.verify_separation([record])
    return record


def run_part(args, plan, scenes, campaign, admission):
    start = time.monotonic()
    write_json(args.output / "owner.json", admission)
    args.scenes = scenes
    bottle.collect(args, plan)
    record = audit_part(args.output, plan, scenes, admission["source"], args.gpu, campaign)
    record.update(admission=admission, seconds=time.monotonic() - start)
    write_json(args.output / "seal.json", record)
    print(f"sealed {args.output} {record['manifest_sha256']}", flush=True)


def check_pilot(root, slot, source, campaign, host, index, uuid):
    pilot = root / "qualification" / f"slot-{slot:02d}"
    seal = scale.read(pilot / "seal.json")
    admission = seal["admission"]
    if (seal["campaign"] != campaign or seal["scenes"] != [3570 + slot]
            or seal["source"] != source or seal["uuid"] != uuid
            or (admission["host"], admission["index"]) != (host, index)
            or seal["manifest_sha256"] != digest(pilot / "manifest.jsonl")
            or seal["counts"]["attempts"] != 5
            or not list(pilot.glob(f"lease-{uuid}-*-finished.json"))):
        raise ValueError("qualification proof differs from this worker")


def worker(root, mode, plan, campaign, slot, production_batches, admission):
    args = SimpleNamespace(gpu=admission["uuid"])

    def collect(args, plan):  # Runs while both project GPU locks are held.
        devices = root / "devices"
        devices.mkdir(exist_ok=True)
        active = devices / f"{args.gpu}.active"
        active.mkdir()  # A crash leaves the marker for operator reconciliation.
        write_json(active / "owner.json", admission)
        try:
            if mode == "qualify":
                parent = root / "qualification"
                parent.mkdir(exist_ok=True)
                args.output = parent / f"slot-{slot:02d}"
                args.output.mkdir()
                run_part(args, plan, [3570 + slot], campaign, admission)
            else:
                parent = root / "parts"
                parent.mkdir(exist_ok=True)
                for i, scenes in enumerate(production_batches):
                    args.output = parent / f"part-{i:02d}"
                    try:
                        args.output.mkdir()
                    except FileExistsError:
                        continue  # Durable claim. Final publishing requires every seal.
                    run_part(args, plan, scenes, campaign, admission)
        except BaseException as exc:
            write_json(active / "failure.json", dict(error=repr(exc)))
            raise
        else:
            (active / "owner.json").rename(devices / f"{args.gpu}-{admission['boot']}-{admission['pid']}.json")
            active.rmdir()
    with_gpu(args, plan, collect)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("qualify", "collect"))
    parser.add_argument("root", type=Path)
    parser.add_argument("source")
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--uuid", required=True)
    args = parser.parse_args()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO, text=True).strip()
    if head != args.source or dirty or digest(REPO / "server/uv.lock") != SERVER_LOCK:
        parser.error("source must be clean and match the requested commit and runtime lock")
    host = socket.gethostname().split(".")[0]
    board = host, args.index
    if board not in FLEET or not re.fullmatch(r"GPU-[a-f0-9-]+", args.uuid):
        parser.error("GPU is outside the approved fleet or the UUID is invalid")
    device_uuid = subprocess.check_output(
        ["nvidia-smi", "-i", str(args.index), "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip()
    if device_uuid != args.uuid:
        parser.error("requested physical index and UUID disagree")
    slot = FLEET.index(board)
    root = args.root.resolve()
    roles = membership()
    campaign = bind_campaign(root, head, roles)
    if args.mode == "collect":
        check_pilot(root, slot, head, campaign, host, args.index, args.uuid)
    admission = dict(host=host, index=args.index, uuid=args.uuid, source=head, mode=args.mode,
                     campaign=campaign, utc=datetime.now(timezone.utc).isoformat(),
                     pid=os.getpid(), boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                     process_start=Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19])
    worker(root, args.mode, bottle.make_plan(False, scene_count=3580),
           campaign, slot, batches(roles), admission)


if __name__ == "__main__":
    main()
