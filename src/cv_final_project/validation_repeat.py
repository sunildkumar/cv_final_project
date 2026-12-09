"""Repeat only previously timed validation clips. Never join these into primary labels."""

import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from .video import annotations as a


def run(prior, ledger):
    rows = []
    original = {}
    for line in (prior / "labels.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["split"] != "val" or r["onset_frame"] is None:
            continue
        if not 140 <= r["scene_id"] < 170 or not r["episode_id"].startswith(
            "task3-moderate/"
        ):
            raise ValueError("unexpected validation identity")
        row = {
            k: r[k]
            for k in (
                "episode_id",
                "scene_id",
                "split",
                "video_sha256",
                "frames",
                "fps",
                "stop_reason",
                "plan_sha256",
            )
        }
        rel = Path("raw") / a.relative(row) / "episode.mp4"
        dest = ledger / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copyfile(prior / rel, dest)
        if a.digest(dest) != row["video_sha256"]:
            raise ValueError(dest)
        rows.append(row)
        original[row["episode_id"]] = r["onset"]
    if len(rows) != 101 or len(original) != 101:
        raise ValueError("expected all 101 timed validation failures")
    a.annotate(ledger, rows, Decimal("100"), live_credit=True)
    labels = [
        dict(
            a.proposal(ledger, r),
            source="gemini-repeat-v1",
            model=a.MODEL,
            prompt_sha256=hashlib.sha256(a.PROMPT.encode()).hexdigest(),
        )
        for r in rows
    ]
    out = ledger / "validation-repeat-v1.jsonl"
    a.immutable_jsonl(out, labels)
    drift = np.array(
        [
            float(
                abs(Decimal(str(r["onset"])) - Decimal(str(original[r["episode_id"]])))
            )
            for r in labels
            if r["onset"] is not None
        ]
    )
    print(
        json.dumps(
            dict(
                n=len(rows),
                numeric=len(drift),
                null=len(rows) - len(drift),
                quantiles=np.quantile(drift, [0, 0.25, 0.5, 0.75, 0.9, 1]).tolist(),
                within04=int((drift <= 0.4).sum()),
                within08=int((drift <= 0.8).sum()),
                beyond32=int((drift > 3.2).sum()),
                cost=sum(r["cost"] or 0 for r in labels),
                sha256=a.digest(out),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior", type=Path)
    p.add_argument("ledger", type=Path)
    args = p.parse_args()
    run(args.prior, args.ledger)
