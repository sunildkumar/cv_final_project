"""Qualification, atomic episode dispatch and publication of the raw development cache."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import socket
from tempfile import TemporaryDirectory

import numpy as np

from .bottle_oracle_cache import _sha256, git_revision, package_versions, write_json
from .bottle_raw_encode import encode_episode, make_encoder, qualify
from .encoder import MODEL_ID, MODEL_REVISION


def read_plan(stage, digest):
    path = stage / "plan.json"
    if _sha256(path) != digest:
        raise ValueError("plan digest mismatch")
    plan = json.loads(path.read_text())
    rows = plan["episodes"]
    if (plan["role"] != "development" or plan["encoder"] != MODEL_ID
            or plan["encoder_revision"] != MODEL_REVISION
            or Counter(r["split"] for r in rows) != {"train": 3500, "validation": 150}
            or len(set(r["episode_id"] for r in rows)) != len(rows)
            or any(not re.fullmatch(r"goal2-scene-\d{4}-attempt-[0-4]", r["episode_id"])
                   or r["ends"] != list(range(15, r["frames_total"], 10)) for r in rows)):
        raise ValueError("invalid development plan or sampling grid")
    return plan


def approved(result):
    # Fixed four-clip batches. Reject shifts as large as the historical
    # variable-batch discrepancy, even when GPU memory is sufficient.
    return (result["all_finite"] and len(result["clips"]) == 4
            and result["min_cosine"] is not None and result["min_cosine"] >= .999
            and result["max_relative_l2"] is not None and result["max_relative_l2"] <= .04
            and 0 < result["cuda_peak_allocated_bytes"] < 22 * 2**30)


def work(stage, digest, plan, run, mode):
    import torch

    rows = plan["episodes"]
    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    identity = dict(source=git_revision(), plan_sha256=digest, gpu=uuid,
                    host=socket.gethostname(), runtime=package_versions())
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("expected one admitted BF16 GPU")
    if mode == "build":
        gate = json.loads((stage / f"{uuid}.approved.json").read_text())
        proof = stage / gate["run"]
        receipt = json.loads((proof / "qualification.json").read_text())
        if (receipt["identity"] != identity or not approved(receipt["metrics"])
                or _sha256(proof / "qualification.json") != gate["sha256"]
                or not (proof / "finish").read_text().startswith("exit=0 ")):
            raise ValueError("unverified hardware admission")
    encoder = make_encoder()
    if mode == "qualify":
        row = next(r for r in rows if r["split"] == "train" and len(r["reuse"]) >= 4)
        result = qualify(row, encoder)
        write_json(run / "qualification.json", dict(identity=identity, metrics=result))
        if not approved(result):
            raise RuntimeError("failed reference replay")
        return
    # One shared, immutable claim per episode. A failed attempt leaves its
    # staging directory for diagnosis, never an apparently complete file.
    dest = stage / "episodes"
    dest.mkdir(exist_ok=True)
    done = {p.name for p in dest.iterdir()}
    for row in rows:
        name = row["episode_id"]
        if name in done:
            continue
        claim = dest / name
        try:
            claim.mkdir()
        except FileExistsError:
            continue
        write_json(claim / "owner.json", dict(run=run.name, **identity))
        stats = encode_episode(row, encoder, claim / "tokens.npy")
        receipt = dict(**stats, run=run.name, **identity)
        write_json(claim / "pending.json", receipt)
        (claim / "pending.json").rename(claim / "receipt.json")
        print(name, stats["reused"], stats["encoded"])


def audit_episode(stage, row, digest):
    name = row["episode_id"]
    folder = stage / "episodes" / name
    receipt = json.loads((folder / "receipt.json").read_text())
    path = folder / "tokens.npy"
    if (receipt["episode_id"] != name or receipt["plan_sha256"] != digest
            or receipt["decoded_video_sha256"] != row["video_sha256"]
            or receipt["reused"] != len(row["reuse"])
            or receipt["encoded"] != len(row["ends"]) - len(row["reuse"])
            or _sha256(path) != receipt["sha256"]):
        raise ValueError(f"receipt or payload mismatch for {name}")
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if data.shape != (len(row["ends"]), 2048, 1024) or data.dtype != np.float16:
        raise ValueError(f"unexpected array for {name}")
    record = {k: row[k] for k in ("episode_id", "group_id", "split", "frames_total",
                                  "ends", "video_sha256")}
    return dict(**record, path=str(path.relative_to(stage)), sha256=receipt["sha256"],
                gpu=receipt["gpu"], source=receipt["source"])


def publish(stage, digest, plan):
    from concurrent.futures import ThreadPoolExecutor
    index = stage / "index.json"
    if index.exists():
        raise FileExistsError(index)
    rows = plan["episodes"]
    if {p.name for p in (stage / "episodes").iterdir()} != {r["episode_id"] for r in rows}:
        raise ValueError("incomplete episode set")
    with ThreadPoolExecutor(max_workers=4) as pool:
        entries = list(pool.map(lambda row: audit_episode(stage, row, digest), rows))
    result = {**plan, "episodes": entries, "plan_sha256": digest}
    with TemporaryDirectory(dir=stage) as temp:
        pending = Path(temp) / "index.json"
        write_json(pending, result)
        index.hardlink_to(pending)
    print(_sha256(index))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("qualify", "build", "publish"))
    parser.add_argument("stage", type=Path)
    parser.add_argument("digest")
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    plan = read_plan(args.stage, args.digest)
    if args.mode == "publish":
        publish(args.stage, args.digest, plan)
    else:
        work(args.stage, args.digest, plan, args.run, args.mode)
