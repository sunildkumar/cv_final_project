"""Acquire five blinded same-prompt judgments, retaining all equivalent paid draws."""

import argparse, hashlib, json, statistics
from pathlib import Path
from decimal import Decimal
from .video import annotations as a


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("primary", type=Path)
    p.add_argument("ledger", type=Path)
    p.add_argument(
        "--frozen-test-plan",
        type=Path,
        help="Only after explicit release. Bind a nonempty frozen plan and collect held-out draws separately.",
    )
    args = p.parse_args()
    held = args.frozen_test_plan is not None
    if held:
        if not args.frozen_test_plan.read_bytes().strip():
            raise ValueError("empty frozen plan")
        a.immutable_jsonl(
            args.ledger / "five-test-plan.jsonl",
            [dict(sha256=a.digest(args.frozen_test_plan))],
        )
    root = args.ledger / ("five-test-v1" if held else "five-v1")
    root.mkdir(exist_ok=True)
    prompt = hashlib.sha256(a.PROMPT.encode()).hexdigest()
    repeat = (
        {}
        if held
        else {
            r["episode_id"]: r
            for name in ("repeat-only.jsonl", "validation-repeat-v1.jsonl")
            for r in read(args.ledger / name)
        }
    )
    all_rows = []
    groups = (("test", None),) if held else (("val", 101), ("train", 461))
    for split, count in groups:
        rows = [
            r
            for r in read(args.primary / "labels.jsonl")
            if r["split"] == split and r["onset"] is not None
        ]
        if (
            not rows
            or len(rows) != len({r["episode_id"] for r in rows})
            or count is not None
            and len(rows) != count
        ):
            raise ValueError("unexpected eligible inventory")
        work = []
        draws = {}
        for r in rows:
            e = r["episode_id"]
            assert (
                r["model"] == a.MODEL
                and r["prompt_sha256"] == prompt
                and r["scene_id"]
                in {
                    "train": range(140),
                    "val": range(140, 170),
                    "test": range(170, 200),
                }[split]
            )
            src = (args.primary / r["video"]).resolve()
            assert a.digest(src) == r["video_sha256"]
            draws[e] = [r["onset"]]
            if e in repeat:
                old = repeat[e]
                assert old["video_sha256"] == r["video_sha256"]
                draws[e].append(old.get("repeat", old.get("onset")))
            for i in range(len(draws[e]), 5):
                request = dict(episode_id=f"five/draw-{i}/" + a.relative(r))
                dest = root / "raw" / a.relative(request) / "episode.mp4"
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    dest.symlink_to(src)
                assert dest.resolve() == src
                work.append((e, request))
        a.annotate(
            root,
            [r for e, r in work],
            Decimal("5" if held else "25"),
            live_credit=True,
            floor=Decimal("2.5"),
            workers=10,
        )
        for e, r in work:
            draws[e].append(a.proposal(root, r)["onset"])
        for r in rows:
            seconds = draws[r["episode_id"]]
            valid = [x for x in seconds if x is not None]
            assert len(seconds) == 5 and valid
            all_rows.append(
                dict(
                    **{
                        k: r[k]
                        for k in ("episode_id", "scene_id", "split", "video_sha256")
                    },
                    seconds=seconds,
                    mean_seconds=statistics.mean(valid),
                    sd_seconds=statistics.stdev(valid) if len(valid) > 1 else None,
                    model=a.MODEL,
                    prompt_sha256=prompt,
                )
            )
        path = (
            args.ledger
            / (
                {
                    "test": "five-test-v1.jsonl",
                    "val": "five-val-v1.jsonl",
                    "train": "five-v1.jsonl",
                }[split]
            )
        )
        a.immutable_jsonl(path, all_rows)
        print(path, a.digest(path), flush=True)


if __name__ == "__main__":
    main()
