"""Plan and build the Scale3 expansion of the continuous development cache."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory

from ..bottle_raw_loader import RawTokenCache
from .bottle_oracle_cache import FPS, FRAMES, git_revision, package_versions
from .bottle_raw_encode import encode_episode, make_encoder, qualify
from .bottle_raw_plan import STRIDE, TOKEN_BYTES, TOKEN_DTYPE, TOKEN_SHAPE
from .bottle_raw_queue import approved, audit_episode
from .collection import digest, write_json
from .encoder import MODEL_ID, MODEL_REVISION

LEGACY_INDEX = "ff22974b1818167a9cad9eb51f0a0d9c8037e4d6ae745503a3a648d31d507ce5"
LEGACY_PLAN = "7f65a8a6b5df112d098ecb777cd06b5776863d6d54be7465d4fcf64fdc05dc60"
PROTOCOL = "bottle-scale3-cache-v1"


def read(path, expected=None):
    if expected is not None and digest(path) != expected:
        raise ValueError(f"input digest differs: {path}")
    return json.loads(path.read_text())


def atomic_json(path, data):
    with TemporaryDirectory(dir=path.parent) as temp:
        pending = Path(temp) / path.name
        write_json(pending, data)
        path.hardlink_to(pending)


def role_counts(rows):
    groups = {}
    for row in rows:
        group = row["group_id"]
        if groups.setdefault(group, row["split"]) != row["split"]:
            raise ValueError(f"scene crosses roles: {group}")
    counts = Counter(row["group_id"] for row in rows)
    if any(count != 5 for count in counts.values()):
        raise ValueError("incomplete five-attempt group")
    return dict(Counter(groups.values()))


def make_plan(index_path, index_sha, legacy_path, stage):
    index_path, legacy_path = (p.resolve(strict=True) for p in (index_path, legacy_path))
    expanded = read(index_path, index_sha)
    old = read(legacy_path, LEGACY_INDEX)
    if (expanded["protocol"] != "goal2-bottle-scale3-v1"
            or expanded["legacy_development_plan_sha256"] != LEGACY_PLAN
            or old["plan_sha256"] != LEGACY_PLAN
            or (old["encoder"], old["encoder_revision"]) != (MODEL_ID, MODEL_REVISION)
            or (old["fps"], old["frames_per_clip"], old["stride_frames"]) != (FPS, FRAMES, STRIDE)
            or old["token_shape"] != list(TOKEN_SHAPE) or old["token_dtype"] != TOKEN_DTYPE.name):
        raise ValueError("input schema, encoder or sampling grid differs")
    legacy = {row.episode_id: row for row in RawTokenCache(legacy_path).episodes}
    rows = []
    for original in expanded["episodes"]:
        row = {key: original[key] for key in (
            "episode_id", "group_id", "split", "frames_total", "video_sha256", "ends", "video_path",
        )}
        row.update(reuse={}, cohort=original["source"])
        episode_id = row["episode_id"]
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
                       reuse={str(end): i for i, end in enumerate(row["ends"])})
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
    budget = dict(new_raw_bytes=new_clips * TOKEN_BYTES, pooled_bytes=all_clips * 17 * 1024 * 4)
    plan = dict(schema_version=1, role="development", protocol=PROTOCOL, index_sha256=index_sha,
                legacy_raw_index_sha256=LEGACY_INDEX, encoder=MODEL_ID, encoder_revision=MODEL_REVISION,
                fps=FPS, frames_per_clip=FRAMES, stride_frames=STRIDE,
                token_shape=list(TOKEN_SHAPE), token_dtype=TOKEN_DTYPE.name,
                counts=counts, payload_budget=budget, episodes=rows)
    stage.mkdir(parents=True, exist_ok=True)
    atomic_json(stage / "plan.json", plan)
    print(json.dumps({"counts": counts, "budget": budget}, sort_keys=True))


def work(stage, plan_sha, plan, run, mode):
    import torch

    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    identity = dict(source=git_revision(), plan_sha256=plan_sha, gpu=uuid,
                    host=socket.gethostname(), runtime=package_versions())
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("expected one admitted BF16 GPU")
    if mode == "build":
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
        try:
            claim.mkdir()
        except FileExistsError:
            continue
        write_json(claim / "owner.json", dict(run=run.name, **identity))
        stats = encode_episode(row, encoder, claim / "tokens.npy")
        write_json(claim / "receipt.json", dict(**stats, run=run.name, **identity))
        print(row["episode_id"], stats["encoded"], flush=True)


def reuse_episode(stage, row):
    """Alias a verified, read-only v1 array to the loader's within-stage path."""
    source = Path(row["tokens_path"])
    if digest(Path(row["video_path"])) != row["video_sha256"] or digest(source) != row["tokens_sha256"]:
        raise ValueError(f"legacy payload differs: {row['episode_id']}")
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


def publish(stage, plan_sha, plan):
    from concurrent.futures import ThreadPoolExecutor

    new = [row for row in plan["episodes"] if row["cohort"] == "scale3"]
    if {item.name for item in (stage / "episodes").iterdir()} != {row["episode_id"] for row in new}:
        raise ValueError("encoded scale3 membership is incomplete")
    if (stage / "index.json").exists():
        raise FileExistsError(stage / "index.json")

    for row in new:
        folder = stage / "episodes" / row["episode_id"]
        owner = read(folder / "owner.json")
        receipt = read(folder / "receipt.json")
        identity = ("run", "source", "host", "gpu", "runtime", "plan_sha256")
        if any(receipt[key] != owner[key] for key in identity):
            raise ValueError(f"cache receipt owner differs: {folder}")
        run_name = receipt["run"]
        if Path(run_name).name != run_name or "-build." not in run_name:
            raise ValueError(f"invalid build receipt name: {folder}")
        run = stage / run_name
        start = dict(line.split("=", 1) for line in (run / "start").read_text().splitlines() if "=" in line)
        if (start["mode"] != "build" or start["plan"] != plan_sha
                or (start["host"], start["uuid"], start["source"])
                != (receipt["host"], receipt["gpu"], receipt["source"])
                or not (run / "finish").read_text().startswith("exit=0 ")):
            raise ValueError(f"cache worker exit or launch identity differs: {folder}")

    def register(row):
        if row["cohort"] == "scale3":
            record = audit_episode(stage, row, plan_sha)
        else:
            record = reuse_episode(stage, row)
        return dict(**record, cohort=row["cohort"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(register, plan["episodes"]))
    atomic_json(stage / "index.json", dict(**{key: value for key, value in plan.items() if key != "episodes"},
                                           plan_sha256=plan_sha, episodes=records))
    print(digest(stage / "index.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "qualify", "build", "publish"))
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
        else:
            work(args.stage, args.digest, plan, args.run, args.mode)


if __name__ == "__main__":
    main()
