"""Compact per-task tables and conditional continuation counts for the report."""

import argparse, csv, json
from pathlib import Path
from collections import Counter


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rows = list(map(json.loads, (args.out / "events.jsonl").read_text().splitlines()))
    support = list(csv.DictReader((args.out / "support.csv").open()))
    for task in sorted({r["task"] for r in rows}):
        group = [r for r in rows if r["task"] == task]
        won = [r for r in group if r["events"]["native"]["status"] == "observed"]
        follow = [r["followup"] for r in won if r["followup"] is not None]
        print(
            task,
            len(group),
            "native",
            len(won),
            "contact",
            sum(r["held_at_success"] for r in won),
            "followup",
            len(follow),
        )
        for key in [
            "retained_end",
            "retained_always",
            "loss_then_return",
            "finger_end",
            "target_end",
            "stable_end",
            "target_rest_end",
            "ever_settled",
        ]:
            print(key, sum(f[key] for f in follow))
        for key in ["first_release_relative", "first_tip_relative"]:
            print(key, Counter(f[key] for f in follow))
        for noisy in [False, True]:
            a = [r for r in group if bool(r["noise_std"]) == noisy]
            print(
                "noisy",
                noisy,
                len(a),
                "native",
                sum(r in won for r in a),
                "stable",
                sum(bool(r["followup"] and r["followup"]["stable_end"]) for r in a),
            )
        for e in support:
            if (
                e["task"] == task
                and e["horizon_s"] == "3.2"
                and e["event"]
                in ["grasp", "lift", "release", "native", "tip", "target_contact"]
            ):
                print(
                    e["event"],
                    *[
                        e[k]
                        for k in [
                            "observed",
                            "absent",
                            "censored",
                            "ineligible",
                            "mixed_scenes",
                            "timing_varies",
                            "matched_scenes",
                            "positive_episodes",
                            "advance_episodes",
                            "negative_episodes",
                            "positive_clips",
                            "negative_clips",
                            "lead_p50",
                        ]
                    ],
                )
        for target in ["native", "stable"]:

            def positive(r):
                return (
                    r in won
                    if target == "native"
                    else bool(r["followup"] and r["followup"]["stable_end"])
                )

            if target == "stable" and len(won) != len(follow):
                continue
            for noisy in [False, True]:
                ids = {r["scene_id"] for r in group}
                print(
                    target,
                    "noisy-only",
                    noisy,
                    "mixed",
                    sum(
                        len(
                            {
                                positive(r)
                                for r in group
                                if r["scene_id"] == i and (not noisy or r["noise_std"])
                            }
                        )
                        > 1
                        for i in ids
                    ),
                )


if __name__ == "__main__":
    main()
