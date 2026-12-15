"""Stream only verified moderate timeouts to the isolated Gemini ledger."""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import subprocess
import time

import av

from . import annotations as a
from .task3 import ExtraPlan, ModeratePlan

REMOTE = "bumbershoot1:cv-task3-moderate/outputs/"


def sync(root, remote, extra):
    receipts = root / "receipts"
    receipts.mkdir(exist_ok=True)
    subprocess.run(["rsync", "-a", "--include=scene-*/", "--include=attempt-*/",
                    "--include=receipt.json", "--exclude=*", remote+"production/", receipts], check=True)
    rows = []
    plan = (ExtraPlan if extra else ModeratePlan)("", "", "")
    paths = sorted(receipts.glob("scene-*/attempt-*/receipt.json"))
    for path in paths:
        row = a.read(path)
        if extra and row["scene_id"] >= 200+extra:
            continue
        expected = list(plan.attempts(row["scene_id"]))[row["attempt"]]
        if (any(row[k] != v for k, v in expected.items())
                or path.parent.relative_to(receipts).as_posix() != a.relative(row)):
            raise ValueError(path)
        if row["stop_reason"] == "success":
            continue
        if row["stop_reason"] != "environment_time_limit" or (row["frames"], row["fps"]) != (521, 20):
            raise ValueError(path)
        rows.append({k: row[k] for k in ("episode_id", "split", "scene_id", "video_sha256",
                                          "frames", "fps", "stop_reason", "plan_sha256")})
    files = root / "files.txt"
    files.write_text("".join(a.relative(r)+"/episode.mp4\n" for r in rows))
    raw = root / "raw"
    raw.mkdir(exist_ok=True)
    subprocess.run(["rsync", "-a", "--files-from="+str(files), remote+"production/", raw], check=True)
    for row in rows:
        path = raw / a.relative(row) / "episode.mp4"
        if a.digest(path) != row["video_sha256"]:
            raise ValueError(path)
        with av.open(str(path)) as video:
            stream = video.streams.video[0]
            if stream.frames != 521 or stream.average_rate != 20:
                raise ValueError(path)
    return sum(not extra or int(p.parent.parent.name[6:]) < 200+extra for p in paths), rows


def run(root, extra=None):
    remote = "bumbershoot1:cv-moderate-extra/outputs/" if extra else REMOTE
    expected = 5*extra if extra else 1000
    final = f"labels-{extra}.jsonl" if extra else "labels.jsonl"
    root.mkdir(parents=True, exist_ok=True)
    while True:
        count, rows = sync(root, remote, extra)
        print("receipts", count, "timeouts", len(rows), flush=True)
        a.write_json(root / "sample.json", rows)
        a.annotate(root, rows, Decimal("100" if extra else "5"), live_credit=bool(extra))
        labels = [dict(a.proposal(root, r), model=a.MODEL,
                       prompt_sha256=hashlib.sha256(a.PROMPT.encode()).hexdigest()) for r in rows]
        name = final if count == expected else "partial.jsonl"
        path = root / name
        temp = root / ".next"
        temp.write_text("".join(json.dumps(r, allow_nan=False)+"\n" for r in labels))
        if path.exists() and count == expected and temp.read_bytes() != path.read_bytes():
            raise ValueError("immutable final labels differ")
        temp.replace(path)
        subprocess.run(["ssh", "bumbershoot1", "mkdir -p "+remote.split(":")[1]+"annotations"], check=True)
        subprocess.run(["rsync", "-a", path, remote+"annotations/"], check=True)
        if count == expected:
            review = root
            if extra:
                review = root/f"review-{extra}"
                review.mkdir(exist_ok=True)
                if not (review/"raw").exists():
                    (review/"raw").symlink_to("../raw",target_is_directory=True)
            a.export(review, rows, labels=labels)
            return
        time.sleep(45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--extra", type=int, choices=(50,140))
    args = parser.parse_args()
    run(args.root,args.extra)
