"""Audit event opportunities in completed three-task rollout receipts."""

import argparse, csv, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from .pilot_events import analyze
from .pilot_followup import followup


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def finger_contacts(a, legacy=False):
    names = a["body_names"].tolist()
    parent = a["body_parent"]

    def descendants(i):
        mask = np.arange(len(names)) == i
        for j, p in enumerate(parent):
            if p > j:
                raise ValueError("invalid body order")
            mask[j] |= mask[p]
        return mask

    obj = descendants(int(a["object_body_id"]))
    x, y = a["contact_body"].T
    offsets = a["contact_offsets"]
    if offsets[0] != 0 or offsets[-1] != len(x) or np.any(np.diff(offsets) < 0):
        raise ValueError("invalid offsets")
    result = dict(a)
    for side in ("left", "right"):
        finger = descendants(names.index("gripper0_" + side + "finger"))
        hits = (obj[x] & finger[y]) | (obj[y] & finger[x])
        actual = np.diff(np.r_[0, hits.cumsum()][offsets]) > 0
        key = side + "_contact"
        if not np.array_equal(actual, a[key]) and (
            not legacy or np.any(a[key] & ~actual)
        ):
            raise ValueError("contact mismatch " + side)
        result[key] = actual
    return result


def episode(path, legacy=False):
    r = json.loads(path.read_text())
    d = path.parent
    task = d.parent.parent.name
    if (
        task not in ("book", "bowl", "bottle")
        or r["fps"] != 20
        or int(d.parent.name.split("-")[1]) != r["scene_id"]
    ):
        raise ValueError(f"unexpected receipt {path}")
    for file, key in [
        ("episode.mp4", "video_sha256"),
        ("trajectory.npz", "trajectory_sha256"),
        ("observables.npz", "observables_sha256"),
    ]:
        if digest(d / file) != r[key]:
            raise ValueError(f"checksum mismatch {d / file}")
    with np.load(d / "observables.npz") as raw:
        a = finger_contacts(raw, legacy)
        n = r["frames"]
        if a["predicates"].shape != (n, 1) or not np.array_equal(
            a["predicates"][:, 0], a["success"]
        ):
            raise ValueError("expected one native placement predicate")
        if a["success"][:-1].any():
            raise ValueError("unexpected continuation after success")
        axis = None if task == "book" else [0, 0, 1]
        z = float(a["object_rot"][0, 2, 2])
        if axis and z < np.cos(np.deg2rad(10)):
            raise ValueError("check upright reference axis")
        facts = analyze(
            a["object_pos"],
            a["object_rot"],
            a["left_contact"],
            a["right_contact"],
            a["predicates"][:, 0],
            a["target_contact"],
            a["success"],
            a["support_contact"],
            axis,
        )
        facts["reset_z_alignment"] = z
        facts["held_at_success"] = bool(
            a["success"][-1] and (a["left_contact"][-1] or a["right_contact"][-1])
        )
        continuation = d / "continuation"
        facts["followup"] = None
        if continuation.exists():
            ext = json.loads((continuation / "extension.json").read_text())
            if (
                ext["native_receipt_sha256"] != digest(path)
                or ext["episode_id"] != r["episode_id"]
                or ext["native_frame"] != n - 1
                or ext["fps"] != 20
                or ext["frames"] != 41
            ):
                raise ValueError("invalid continuation provenance")
            for file, key in [
                ("episode.mp4", "video"),
                ("trajectory.npz", "trajectory"),
                ("observables.npz", "observables"),
            ]:
                if digest(continuation / file) != ext[key + "_sha256"]:
                    raise ValueError("continuation checksum mismatch")
            with np.load(continuation / "observables.npz") as b:
                facts["followup"] = followup(a, finger_contacts(b, legacy), axis)
    return dict(
        task=task,
        attempt=r["attempt"],
        noise_std=r["noise_std"],
        reset=[r["initial_state_sha256"], r["initial_frame_sha256"]],
        episode_id=r["episode_id"],
        scene_id=r["scene_id"],
        frames=n,
        relative_path=str(d.relative_to(d.parents[2])),
        receipt_sha256=digest(path),
        **facts,
    )


def summarize(rows):
    for task in sorted({r["task"] for r in rows}):
        group = [r for r in rows if r["task"] == task]
        for k in group[0]["events"]:
            by_scene = defaultdict(list)
            for r in group:
                by_scene[r["scene_id"]].append(r["events"][k])
            counts = Counter(r["events"][k]["status"] for r in group)
            mixed = sum(
                {"observed", "absent"} <= {e["status"] for e in es}
                for es in by_scene.values()
            )
            timing = sum(
                len({e["onset"] for e in es if e["onset"] is not None}) > 1
                for es in by_scene.values()
            )
            for h in ("16", "32", "64"):
                matched = []
                for es in by_scene.values():
                    pos, neg = [
                        {t for e in es for t in e["support"][h][side + "_cutoffs"]}
                        for side in ("positive", "negative")
                    ]
                    matched.append(len(pos & neg))
                supports = [r["events"][k]["support"][h] for r in group]
                leads = [v / 20 for s in supports for v in s["lead_frames"]]
                yield dict(
                    task=task,
                    event=k,
                    horizon_s=int(h) / 20,
                    episodes=len(group),
                    scenes=len(by_scene),
                    **{
                        s: counts[s]
                        for s in (
                            "observed",
                            "absent",
                            "censored",
                            "ineligible",
                            "ambiguous",
                        )
                    },
                    mixed_scenes=mixed,
                    timing_varies=timing,
                    matched_scenes=sum(v > 0 for v in matched),
                    matched_scene_cutoffs=sum(matched),
                    **{
                        side + "_episodes": sum(s[side] > 0 for s in supports)
                        for side in ("positive", "negative", "advance")
                    },
                    **{
                        side + "_clips": sum(s[side] for s in supports)
                        for side in ("positive", "negative", "advance")
                    },
                    **{
                        "lead_p" + str(q): float(np.percentile(leads, q))
                        if leads
                        else None
                        for q in (10, 50, 90)
                    },
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--scenes", type=int, required=True)
    p.add_argument("--attempts", type=int, required=True)
    p.add_argument("--tasks", nargs="+", default=["bowl", "bottle", "book"])
    p.add_argument("--legacy-missing-tips", action="store_true")
    args = p.parse_args()
    rows = []
    for task in args.tasks:
        files = sorted((args.root / task).glob("scene-*/attempt-*/receipt.json"))
        counts = Counter(f.parent.parent for f in files)
        if len(counts) != args.scenes or set(counts.values()) != {args.attempts}:
            raise ValueError(f"incomplete {task}: {counts}")
        group = [episode(f, args.legacy_missing_tips) for f in files]
        for scene in {r["scene_id"] for r in group}:
            same = [r for r in group if r["scene_id"] == scene]
            if len({tuple(r["reset"]) for r in same}) != 1 or sorted(
                r["attempt"] for r in same
            ) != list(range(args.attempts)):
                raise ValueError("unmatched scene or attempts")
        rows.extend(group)
    if len({r["episode_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate episode")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "events.jsonl").open("w") as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=f)
    summary = list(summarize(rows))
    with (args.out / "support.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary[0])
        w.writeheader()
        w.writerows(summary)
    print("Verified", len(rows), "episodes")


if __name__ == "__main__":
    main()
