"""Plan and build the Scale3 expansion of the continuous development cache."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
import re
import shutil
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory

from ..bottle_raw_loader import RawTokenCache
from .bottle_oracle_cache import FPS, FRAMES, git_revision, package_versions
from .bottle_raw_encode import encode_episode, make_encoder, qualify
from .bottle_raw_plan import STRIDE, TOKEN_BYTES, TOKEN_DTYPE, TOKEN_SHAPE
from .bottle_raw_queue import approved, audit_episode
from .bottle_scale3_protocol import PROTOCOL as COLLECTION_PROTOCOL, membership
from .collection import digest, write_json
from .encoder import MODEL_ID, MODEL_REVISION

LEGACY_INDEX = "ff22974b1818167a9cad9eb51f0a0d9c8037e4d6ae745503a3a648d31d507ce5"
LEGACY_PLAN = "7f65a8a6b5df112d098ecb777cd06b5776863d6d54be7465d4fcf64fdc05dc60"
PROTOCOL = "bottle-scale3-cache-v1"


def read(path, expected=None):
    payload = path.read_bytes()
    if expected is not None and sha256(payload).hexdigest() != expected:
        raise ValueError(f"input digest differs: {path}")
    return json.loads(payload)


def atomic_json(path, data):
    with TemporaryDirectory(dir=path.parent) as temp:
        pending = Path(temp) / path.name
        write_json(pending, data)
        path.hardlink_to(pending)


def role_counts(rows):
    groups, videos = {}, {}
    for row in rows:
        group = row["group_id"]
        split = row["split"]
        if groups.setdefault(group, split) != split:
            raise ValueError(f"scene crosses roles: {group}")
        if videos.setdefault(row["video_sha256"], split) != split:
            raise ValueError(f"video hash crosses roles: {group}")
    counts = Counter(row["group_id"] for row in rows)
    if any(count != 5 for count in counts.values()):
        raise ValueError("incomplete five-attempt group")
    return dict(Counter(groups.values()))


def source_identity(path):
    stat = path.stat()
    return dict(device=stat.st_dev, inode=stat.st_ino, bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def verify_legacy(row, stage, *, verify_hashes):
    source = Path(row["tokens_path"])
    before = source_identity(source)
    if (before != row["tokens_identity"] or before["device"] != stage.stat().st_dev
            or not source.is_file() or source.resolve(strict=True) != source):
        raise ValueError(f"legacy array or shared filesystem changed: {source}")
    if verify_hashes and (digest(source) != row["tokens_sha256"]
                          or digest(Path(row["video_path"])) != row["video_sha256"]
                          or source_identity(source) != before):
        raise ValueError(f"legacy raw array or video failed integrity verification: {source}")


def require_capacity(stage, plan, completed_bytes=0):
    budget = plan["payload_budget"]
    remaining = max(0, budget["new_raw_bytes"] - completed_bytes) + budget["pooled_bytes"]
    # Allow for NPY headers, manifests, stdout, atomic payloads and the label audit.
    reserve = max(2**30, remaining // 20)
    free = shutil.disk_usage(stage).free
    fs = os.statvfs(stage)
    if free < remaining + reserve:
        raise ValueError(f"cache needs {remaining + reserve} free bytes, observed {free}")
    if fs.f_files and fs.f_favail < budget["conservative_new_inodes"]:
        raise ValueError("insufficient free inodes for the expanded cache")
    return dict(free_bytes=free, minimum_free_bytes=remaining + reserve, free_inodes=fs.f_favail)


def approved_source(plan):
    if git_revision() != plan["source"]:
        raise ValueError("executed source differs from reviewed cache plan")



def verify_scale3_row(row, roles):
    group = row["group_id"]
    attempt = row["episode_id"].removeprefix(f"{group}-attempt-")
    if (roles.get(group) != row["split"] or attempt not in ("0", "1", "2", "3", "4")
            or Path(row["video_path"]).parts[-3:] != (
                f"scene-{group.removeprefix('goal2-scene-')}", f"attempt-{attempt}", "full.mp4",
            )):
        raise ValueError(f"Scale3 footage or frozen development assignment differs: {row['episode_id']}")


def make_plan(index_path, index_sha, legacy_path, stage):
    index_path, legacy_path = (p.resolve(strict=True) for p in (index_path, legacy_path))
    expanded = read(index_path, index_sha)
    old = read(legacy_path, LEGACY_INDEX)
    if (expanded["protocol"] != COLLECTION_PROTOCOL
            or expanded["legacy_development_plan_sha256"] != LEGACY_PLAN
            or old["plan_sha256"] != LEGACY_PLAN
            or (old["encoder"], old["encoder_revision"]) != (MODEL_ID, MODEL_REVISION)
            or (old["fps"], old["frames_per_clip"], old["stride_frames"]) != (FPS, FRAMES, STRIDE)
            or old["token_shape"] != list(TOKEN_SHAPE) or old["token_dtype"] != TOKEN_DTYPE.name):
        raise ValueError("input schema, encoder or sampling grid differs")
    legacy = {row.episode_id: row for row in RawTokenCache(legacy_path).episodes}
    roles = {f"goal2-scene-{scene:04d}": split for scene, split in membership().items()}
    rows = []
    for original in expanded["episodes"]:
        row = {key: original[key] for key in (
            "episode_id", "group_id", "split", "frames_total", "video_sha256", "ends", "video_path",
        )}
        row.update(reuse={}, cohort=original["source"])
        episode_id = row["episode_id"]
        if row["cohort"] == "scale3":
            verify_scale3_row(row, roles)
        footage = Path(row["video_path"])
        if (not footage.is_absolute() or footage.resolve(strict=True) != footage
                or not row["ends"] or row["ends"] != list(range(FRAMES - 1, row["frames_total"], STRIDE))
                or episode_id not in [f"{row['group_id']}-attempt-{i}" for i in range(5)]):
            raise ValueError(f"invalid production footage or clip grid: {episode_id}")
        if row["cohort"] == "legacy-development":
            source = legacy.pop(episode_id)
            fields = ("group_id", "split", "frames_total", "video_sha256")
            if any(getattr(source, key) != row[key] for key in fields) or list(source.ends) != row["ends"]:
                raise ValueError(f"legacy token/footage identity differs: {episode_id}")
            row.update(tokens_path=str(source.path), tokens_sha256=source.sha256,
                       tokens_identity=source_identity(source.path), reuse={str(end): i for i, end in enumerate(row["ends"])})
        elif row["cohort"] != "scale3":
            raise ValueError(f"unrecognized development source: {episode_id}")
        rows.append(row)
    if (legacy or len({row["episode_id"] for row in rows}) != 16_500
            or len(rows) != 16_500 or role_counts(rows) != {"train": 3000, "validation": 300}):
        raise ValueError("expanded or legacy inventory differs")
    counts = {}
    for split in ("train", "validation"):
        for cohort in ("legacy-development", "scale3"):
            members = [row for row in rows if (row["split"], row["cohort"]) == (split, cohort)]
            windows = sum(len(row["ends"]) for row in members)
            counts[f"{split}/{cohort}"] = {
                "episodes": len(members), "windows": windows,
                "reused": sum(len(row["reuse"]) for row in members),
            }
    if [counts[key]["episodes"] for key in (
        "train/legacy-development", "train/scale3", "validation/legacy-development", "validation/scale3",
    )] != [3500, 11500, 150, 1350]:
        raise ValueError("expanded cohort schedule differs")
    new_clips = sum(c["windows"] - c["reused"] for c in counts.values())
    all_clips = sum(c["windows"] for c in counts.values())
    budget = dict(new_raw_bytes=new_clips * TOKEN_BYTES, pooled_bytes=all_clips * 17 * 1024 * 4,
                  conservative_new_inodes=5 * len(rows) + 2048)
    plan = dict(schema_version=1, role="development", protocol=PROTOCOL, index_sha256=index_sha,
                source=git_revision(),
                legacy_raw_index_sha256=LEGACY_INDEX, encoder=MODEL_ID, encoder_revision=MODEL_REVISION,
                fps=FPS, frames_per_clip=FRAMES, stride_frames=STRIDE,
                token_shape=list(TOKEN_SHAPE), token_dtype=TOKEN_DTYPE.name,
                counts=counts, payload_budget=budget, episodes=rows)
    stage.mkdir(parents=True, exist_ok=True)
    if (stage / "plan.json").exists():
        raise FileExistsError(stage / "plan.json")
    plan["preflight"] = require_capacity(stage, plan)
    for row in rows:
        if row["cohort"] == "legacy-development":
            verify_legacy(row, stage, verify_hashes=True)
    atomic_json(stage / "plan.json", plan)
    print(json.dumps({"counts": counts, "budget": budget}, sort_keys=True))


@contextmanager
def claim_lock(stage):
    with (stage / ".claim.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def prepare_claim(stage, target, owner):
    """Publish an owner-bearing directory atomically without replacing a claim."""
    staging = stage / "pending-claims"
    staging.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=staging) as temporary:
        pending = Path(temporary) / "claim"
        pending.mkdir()
        write_json(pending / "owner.json", owner)
        with claim_lock(stage):
            if target.exists() or target.is_symlink():
                return False
            pending.rename(target)
    return True


def host_id():
    return socket.gethostname().split(".")[0]


def work(stage, plan_sha, plan, run, mode):
    import torch

    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    identity = dict(source=git_revision(), plan_sha256=plan_sha, gpu=uuid,
                    host=host_id(), runtime=package_versions())
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("expected one admitted BF16 GPU")
    approved_source(plan)
    if mode == "build":
        recorded = (stage / "episodes").glob("*/receipt.json")
        completed_bytes = sum(Path(path.parent / "tokens.npy").stat().st_size
                              for path in recorded if (path.parent / "tokens.npy").is_file())
        require_capacity(stage, plan, completed_bytes)
        for row in plan["episodes"]:
            if row["cohort"] == "legacy-development":
                verify_legacy(row, stage, verify_hashes=False)
        gate = read(stage / f"{uuid}.approved.json")
        prior = stage / gate["run"]
        proof = read(prior / "qualification.json", gate["sha256"])
        if (proof["identity"] != identity or not approved(proof["metrics"])
                or not (prior / "finish").read_text().startswith("exit=0 ")):
            raise ValueError("unverified Scale3 cache hardware")
    encoder = make_encoder()
    if mode == "qualify":
        row = next(row for row in plan["episodes"] if row["split"] == "train" and len(row["reuse"]) >= 4)
        metrics = qualify(row, encoder)
        write_json(run / "qualification.json", dict(identity=identity, metrics=metrics))
        if not approved(metrics):
            raise RuntimeError("failed reference replay")
        return
    destination = stage / "episodes"
    destination.mkdir(exist_ok=True)
    for row in plan["episodes"]:
        if row["cohort"] != "scale3":
            continue
        claim = destination / row["episode_id"]
        if claim.exists() or not prepare_claim(stage, claim, dict(run=run.name, **identity)):
            continue
        stats = encode_episode(row, encoder, claim / "tokens.npy")
        write_json(claim / "receipt.json", dict(**stats, run=run.name, **identity))
        print(row["episode_id"], stats["encoded"], flush=True)


def reuse_episode(stage, row):
    """Alias a verified, read-only v1 array to the loader's within-stage path."""
    source = Path(row["tokens_path"])
    verify_legacy(row, stage, verify_hashes=True)
    destination = stage / "legacy" / row["episode_id"]
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "tokens.npy"
    try:
        target.hardlink_to(source)
    except FileExistsError:
        if not target.samefile(source):
            raise ValueError(f"legacy alias points elsewhere: {target}") from None
    record = {key: row[key] for key in (
        "episode_id", "group_id", "split", "frames_total", "ends", "video_sha256",
    )}
    return dict(**record, path=str(target.relative_to(stage)), sha256=row["tokens_sha256"])


def build_start(stage, name, plan_sha, source):
    if not re.fullmatch(r"(?:floodcity|bumbershoot[12])-\d-build\.[A-Za-z0-9]+", name):
        raise ValueError(f"invalid build receipt name: {name}")
    run = stage / name
    start = dict(line.split("=", 1) for line in (run / "start").read_text().splitlines() if "=" in line)
    if (start["mode"] != "build" or start["plan"] != plan_sha or start["source"] != source
            or not re.fullmatch(r"GPU-[a-f0-9-]+", start["uuid"])):
        raise ValueError(f"cache worker launch identity differs: {run}")
    return run, start


def check_receipt(folder, start):
    owner = read(folder / "owner.json")
    receipt = read(folder / "receipt.json")
    identity = ("run", "source", "host", "gpu", "runtime", "plan_sha256")
    if (any(receipt[key] != owner[key] for key in identity)
            or (receipt["host"], receipt["gpu"], receipt["source"], receipt["plan_sha256"])
            != (start["host"], start["uuid"], start["source"], start["plan"])):
        raise ValueError(f"cache receipt owner differs: {folder}")
    return receipt


def released(start):
    if host_id() != start["host"]:
        raise ValueError("reconcile on the original worker host")
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    pid = int(start["pid"])
    if pid <= 1:
        raise ValueError("invalid worker wrapper PID")
    if boot == start["boot"]:
        try:
            proc = Path(f"/proc/{pid}/stat").read_text()
        except FileNotFoundError:
            pass
        else:
            if proc.rsplit(")", 1)[1].split()[19] == start["start"]:
                raise RuntimeError("original build wrapper is still running")
    status = subprocess.check_output(
        ["nvidia-smi", "-i", start["index"], "--query-gpu=uuid,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True,
    ).strip().split(", ")
    apps = subprocess.check_output(
        ["nvidia-smi", "-i", start["uuid"], "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True,
    ).strip()
    if len(status) != 3 or status[0] != start["uuid"] or int(status[1]) > 64 or int(status[2]) or apps:
        raise RuntimeError("original GPU identity or idle check failed")


def reconcile(stage, plan_sha, plan, run_name):
    """Keep independently verified receipts and archive incomplete claims after release."""
    from .collection_parallel import _lease

    approved_source(plan)
    run, start = build_start(stage, run_name, plan_sha, plan["source"])
    uuid = start["uuid"]
    local = Path(f"/run/lock/cv-final-project-{uuid}.lock")
    shared = Path.home() / ".local/share/cv_final_project/gpu-leases" / f"{uuid}.lock"
    if any(not path.is_file() or path.is_symlink() for path in (local, shared)):
        raise ValueError("required existing GPU lock files are absent")
    finish = run / "finish"
    if finish.exists() and finish.read_text().startswith("exit=0 "):
        raise ValueError("successful runs do not need reconciliation")

    with _lease(local), _lease(shared):
        released(start)
        recover_claims(stage, plan_sha, plan, run, start)


def recover_claims(stage, plan_sha, plan, run, start):
    """Reconcile payloads while the caller holds the released worker's locks."""
    finish = run / "finish"
    identity = dict(start_sha256=digest(run / "start"),
                    finish_sha256=digest(finish) if finish.exists() else None)
    receipt_path = run / "reconciled.json"
    if receipt_path.exists():
        receipt = read(receipt_path)
        if any(receipt[key] != value for key, value in identity.items()):
            raise ValueError("existing reconciliation binds different worker evidence")
        return
    archive = stage / "failed-claims" / run.name
    archive.mkdir(parents=True, exist_ok=True)
    records = {"retained": {}, "archived": {path.name: digest(path / "failure.json")
                                             for path in archive.iterdir()}}
    for row in plan["episodes"]:
        if row["cohort"] != "scale3":
            continue
        folder = stage / "episodes" / row["episode_id"]
        if not folder.exists():
            continue
        owner = folder / "owner.json"
        try:
            owner_run = read(owner)["run"]
        except (FileNotFoundError, json.JSONDecodeError, KeyError, TypeError) as error:
            raise ValueError(f"malformed or ownerless final claim needs coordinated review: {folder}") from error
        if owner_run != run.name:
            continue
        try:
            receipt = check_receipt(folder, start)
            if receipt["run"] != run.name:
                raise ValueError("receipt points to a different build")
            audit_episode(stage, row, plan_sha)
        except (ValueError, FileNotFoundError, KeyError) as error:
            pending = archive / folder.name
            evidence = folder / "failure.json"
            if not evidence.exists():
                write_json(evidence, dict(error=str(error)))
            with claim_lock(stage):
                if pending.exists() or pending.is_symlink():
                    raise FileExistsError(pending) from error
                folder.rename(pending)
            records["archived"][folder.name] = digest(pending / "failure.json")
        else:
            records["retained"][folder.name] = digest(folder / "receipt.json")
    atomic_json(receipt_path, dict(**records, **identity))


def verify_worker(stage, folder, plan_sha, source):
    owner = read(folder / "owner.json")
    run, start = build_start(stage, owner["run"], plan_sha, source)
    receipt = check_receipt(folder, start)
    finish = run / "finish"
    if not finish.exists() or not finish.read_text().startswith("exit=0 "):
        reconciled = read(run / "reconciled.json")
        if (reconciled["start_sha256"] != digest(run / "start")
                or reconciled["finish_sha256"] != (digest(finish) if finish.exists() else None)
                or reconciled["retained"].get(folder.name) != digest(folder / "receipt.json")):
            raise ValueError(f"receipt was not retained by release reconciliation: {folder}")
    return receipt["run"]



def publish(stage, plan_sha, plan):
    from concurrent.futures import ThreadPoolExecutor

    new = [row for row in plan["episodes"] if row["cohort"] == "scale3"]
    if {item.name for item in (stage / "episodes").iterdir()} != {row["episode_id"] for row in new}:
        raise ValueError("encoded scale3 membership is incomplete")
    if (stage / "index.json").exists():
        raise FileExistsError(stage / "index.json")

    approved_source(plan)
    builds = sorted({verify_worker(stage, stage / "episodes" / row["episode_id"],
                                   plan_sha, plan["source"]) for row in new})

    def register(row):
        if row["cohort"] == "scale3":
            record = audit_episode(stage, row, plan_sha)
        else:
            record = reuse_episode(stage, row)
        return dict(**record, cohort=row["cohort"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(register, plan["episodes"]))
    atomic_json(stage / "index.json", dict(**{key: value for key, value in plan.items() if key != "episodes"},
                                           plan_sha256=plan_sha, builds=builds, episodes=records))
    print(digest(stage / "index.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "qualify", "build", "reconcile", "publish"))
    parser.add_argument("stage", type=Path)
    parser.add_argument("digest")
    parser.add_argument("--index", type=Path)
    parser.add_argument("--legacy", type=Path)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    if args.mode == "plan":
        if args.index is None or args.legacy is None:
            parser.error("plan needs the sealed development index, its digest and the legacy raw index")
        make_plan(args.index, args.digest, args.legacy, args.stage)
    else:
        plan = read(args.stage / "plan.json", args.digest)
        if plan["protocol"] != PROTOCOL:
            raise ValueError("expected reviewed Scale3 development cache plan")
        if args.mode == "publish":
            publish(args.stage, args.digest, plan)
        elif args.mode == "reconcile":
            if args.run is None:
                parser.error("reconcile needs the original worker run directory name")
            reconcile(args.stage, args.digest, plan, args.run.name)
        else:
            work(args.stage, args.digest, plan, args.run, args.mode)


if __name__ == "__main__":
    main()
