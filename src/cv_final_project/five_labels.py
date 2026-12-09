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
    args = p.parse_args()
    root = args.ledger / "five-v1"
    root.mkdir(exist_ok=True)
    prompt = hashlib.sha256(a.PROMPT.encode()).hexdigest()
    repeat = {
        r["episode_id"]: r
        for name in ("repeat-only.jsonl", "validation-repeat-v1.jsonl")
        for r in read(args.ledger / name)
    }
    all_rows = []
    for split, count in (("val", 101), ("train", 461)):
        rows = [
            r
            for r in read(args.primary / "labels.jsonl")
            if r["split"] == split and r["onset"] is not None
        ]
        assert len(rows) == len({r["episode_id"] for r in rows}) == count
        work = []
        draws = {}
        for r in rows:
            e = r["episode_id"]
            assert (
                r["model"] == a.MODEL
                and r["prompt_sha256"] == prompt
                and 0 <= r["scene_id"] < 170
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
            Decimal("25"),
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
        path = args.ledger / (
            "five-val-v1.jsonl" if split == "val" else "five-v1.jsonl"
        )
        a.immutable_jsonl(path, all_rows)
        print(path, a.digest(path), flush=True)


if __name__ == "__main__":
    main()
