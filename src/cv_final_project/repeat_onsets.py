"""Blinded same-prompt repeatability check on 40 resolved training scenes."""

import argparse
from collections import defaultdict
from decimal import Decimal
import json
from pathlib import Path
import random
import shutil

import numpy as np

from .video import annotations as a


def sample(labels):
    groups = defaultdict(list)
    for line in labels.read_text().splitlines():
        row = json.loads(line)
        if row["split"] == "train" and row["onset_frame"] is not None:
            groups[row["scene_id"]].append(row)
    rng = random.Random(20261208)
    return [
        rng.choice(sorted(groups[i], key=lambda r: r["episode_id"]))
        for i in sorted(rng.sample(sorted(groups), 40))
    ]


def run(prior, ledger):
    rows = sample(prior / "labels.jsonl")
    for row in rows:
        if (
            not row["episode_id"].startswith("task3-moderate/")
            or row["scene_id"] >= 140
        ):
            raise ValueError("unexpected source")
        rel = Path("raw") / a.relative(row) / "episode.mp4"
        source = prior / rel
        if a.digest(source) != row["video_sha256"]:
            raise ValueError(source)
        target = ledger / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
        if a.digest(target) != row["video_sha256"]:
            raise ValueError(target)
    # Same ledger lock and cumulative allowance as the expansion. IDs cannot
    # collide because expansion starts at scene 200. Only video enters request().
    a.annotate(ledger, rows, Decimal("100"), live_credit=True)
    pairs = []
    for row in rows:
        repeat = a.proposal(ledger, {"episode_id": row["episode_id"]})
        delta = (
            None
            if repeat["onset"] is None
            else abs(Decimal(str(repeat["onset"])) - Decimal(str(row["onset"])))
        )
        pairs.append(
            dict(
                episode_id=row["episode_id"],
                video_sha256=row["video_sha256"],
                original=row["onset"],
                repeat=repeat["onset"],
                outcome=repeat["outcome"],
                absolute_delta=None if delta is None else float(delta),
                cost=repeat["cost"],
            )
        )
    a.immutable_jsonl(ledger / "repeat-only.jsonl", pairs)
    drift = np.asarray(
        [r["absolute_delta"] for r in pairs if r["absolute_delta"] is not None]
    )
    print(
        json.dumps(
            dict(
                n=len(rows),
                null=len(rows) - len(drift),
                median=float(np.median(drift)),
                within04=int((drift <= 0.4).sum()),
                within08=int((drift <= 0.8).sum()),
                cost=sum(r["cost"] or 0 for r in pairs),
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
