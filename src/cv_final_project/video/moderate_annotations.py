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
from .task3 import ModeratePlan

REMOTE = "bumbershoot1:cv-task3-moderate/outputs/"


def sync(root):
    receipts = root / "receipts"
    receipts.mkdir(exist_ok=True)
    subprocess.run(["rsync", "-a", "--include=scene-*/", "--include=attempt-*/",
                    "--include=receipt.json", "--exclude=*", REMOTE+"production/", receipts], check=True)
    rows = []
    plan = ModeratePlan("", "", "")
    paths = sorted(receipts.glob("scene-*/attempt-*/receipt.json"))
    for path in paths:
        row = a.read(path)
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
    subprocess.run(["rsync", "-a", "--files-from="+str(files), REMOTE+"production/", raw], check=True)
    for row in rows:
        path = raw / a.relative(row) / "episode.mp4"
        if a.digest(path) != row["video_sha256"]:
            raise ValueError(path)
        with av.open(str(path)) as video:
            stream = video.streams.video[0]
            if stream.frames != 521 or stream.average_rate != 20:
                raise ValueError(path)
    return len(paths), rows


def run(root):
    root.mkdir(parents=True, exist_ok=True)
    while True:
        count, rows = sync(root)
        print("receipts", count, "timeouts", len(rows), flush=True)
        a.write_json(root / "sample.json", rows)
        a.annotate(root, rows, Decimal("5"))
        labels = [dict(a.proposal(root, r), model=a.MODEL,
                       prompt_sha256=hashlib.sha256(a.PROMPT.encode()).hexdigest()) for r in rows]
        name = "labels.jsonl" if count == 1000 else "partial.jsonl"
        path = root / name
        temp = root / ".next"
        temp.write_text("".join(json.dumps(r, allow_nan=False)+"\n" for r in labels))
        if path.exists() and count == 1000 and temp.read_bytes() != path.read_bytes():
            raise ValueError("immutable final labels differ")
        temp.replace(path)
        subprocess.run(["ssh", "bumbershoot1", "mkdir -p ~/cv-task3-moderate/outputs/annotations"], check=True)
        subprocess.run(["rsync", "-a", path, REMOTE+"annotations/"], check=True)
        if count == 1000:
            a.export(root, rows, labels=labels)
            return
        time.sleep(45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
