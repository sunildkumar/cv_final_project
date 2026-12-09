"""Independent reconstruction against pinned hf_libero 0.1.5 geometry."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

TASKS = {
    "bowl": (
        8,
        "on akita_black_bowl_1 plate_1",
        "358b7781437e412c67d6a7648c1c28796b6b1bf117a25e61316cb8dfeb940e5b",
    ),
    "bottle": (
        2,
        "on wine_bottle_1 wooden_cabinet_1_top_side",
        "2ef6f403a8451e216af44158c1a6c975cf8e5058ad02d78367ac0be443d096fe",
    ),
    "book": (
        5,
        "in black_book_1 desk_caddy_1_back_contain_region",
        "07ca32c940d70c065e870452ef9c63e6dfa1d8506e6a86cf9b3763f652ba2d9f",
    ),
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def geometry(task, a, contact):
    d = a["object_pos"] - a["target_pos"]
    if task == "bowl":
        return contact & (d[:, 2] >= 0) & (np.linalg.norm(d[:, :2], axis=1) < 0.03)
    # Reproduce pinned simulator conventions exactly, including rotation direction.
    r = a["target_rot"]
    s = a["target_size"]
    if task == "book":
        extent = np.abs(r @ s)
        return ((d > -extent - [0, 0, 0.01]) & (d < extent)).all(1)
    local = (r @ d[..., None])[..., 0]
    return (
        contact
        & (np.abs(local[:, :2]) < s[:2]).all(1)
        & (local[:, 2] > s[2] - 0.005)
        & (local[:, 2] < s[2] + 0.1)
    )


def contacts(a, i):
    lo, hi = a["contact_offsets"][i : i + 2]
    return a["contact_body"][lo:hi]


def flags(a, legacy):
    parents = a["body_parent"]

    def below(i, root):
        while i and i != root:
            check(0 <= parents[i] < i, "body hierarchy")
            i = parents[i]
        return i == root

    obj = {i for i in range(len(parents)) if below(i, a["object_body_id"])}
    target = {i for i in range(len(parents)) if below(i, a["target_body_id"])}
    fingers = []
    for side in ("left", "right"):
        root = list(a["body_names"]).index("gripper0_" + side + "finger")
        fingers.append(
            {root} if legacy else {i for i in range(len(parents)) if below(i, root)}
        )
    out = []
    for i in range(len(a["success"])):
        other = set()
        for x, y in contacts(a, i):
            if (x in obj) != (y in obj):
                other.add(y if x in obj else x)
        names = lambda ids: [a["body_names"][j].lower().replace("_", "") for j in ids]
        out.append(
            [
                bool(other & target),
                any(
                    not n.startswith(("robot", "gripper"))
                    for n in names(other - target)
                ),
                *[bool(other & finger) for finger in fingers],
            ]
        )
    return np.array(out).T


def segment(path, row, task, rng, legacy):
    import av

    n = row["frames"]
    check(row["steps"] == n - 1 and row["fps"] == 20, "clock")
    for key, file in [
        ("video", "episode.mp4"),
        ("trajectory", "trajectory.npz"),
        ("observables", "observables.npz"),
    ]:
        check(digest(path / file) == row[key + "_sha256"], file)
    with av.open(str(path / "episode.mp4")) as video:
        count = 0
        for i, frame in enumerate(video.decode(video=0)):
            check(
                frame.pts * frame.time_base * 20 == i
                and frame.width == frame.height == 256,
                "video",
            )
            count += 1
        check(count == n, "video length")
    with np.load(path / "trajectory.npz") as f:
        t = dict(f)
    with np.load(path / "observables.npz") as f:
        a = dict(f)
    check(np.array_equal(t["timestamps"], np.arange(n) / 20), "timestamps")
    check(np.allclose(np.diff(a["sim_time"]), 0.05, atol=1e-8), "sim clock")
    check(np.array_equal(a["goal"], [TASKS[task][1].split()]), "goal")
    for k, v in (a | t).items():
        if v.dtype.kind == "f":
            check(np.isfinite(v).all(), k)
        if k.endswith("_rot"):
            check(
                v.shape == (n, 3, 3)
                and np.allclose(v @ v.transpose(0, 2, 1), np.eye(3), atol=1e-6)
                and np.allclose(np.linalg.det(v), 1),
                k,
            )
    size = {
        "book": [0.02775, 0.06216, 0.06046],
        "bottle": [0.12534, 0.09438, 0.00147],
        "bowl": [0, 0, 0],
    }[task]
    check(
        np.allclose(a["target_size"], size, rtol=0, atol=1e-8), "pinned site dimensions"
    )
    offsets = a["contact_offsets"]
    check(
        len(offsets) == n + 1
        and offsets[0] == 0
        and offsets[-1] == len(a["contact_body"])
        and np.all(np.diff(offsets) >= 0),
        "contact offsets",
    )
    check(
        all(
            len(t[k]) == n - 1
            for k in ("actions", "success", "terminated", "truncated", "rewards")
        ),
        "transition lengths",
    )
    proposed = t["proposed_actions"].copy()
    check(proposed.shape == (n - 1, 7), "actions")
    if row["noise_std"]:
        proposed[:, :6] += rng.normal(0, 0.05, (n - 1, 6))
        proposed[:, :6] = proposed[:, :6].clip(-1, 1)
    check(np.array_equal(proposed, t["actions"]), "noise replay")
    for k, v in zip(
        ["target_contact", "support_contact", "left_contact", "right_contact"],
        flags(a, legacy),
        strict=True,
    ):
        check(np.array_equal(a[k], v), k)
    y = geometry(task, a, a["target_contact"])
    check(
        np.array_equal(y, a["success"])
        and np.array_equal(y[:, None], a["predicates"])
        and np.array_equal(y[1:], t["success"]),
        "geometry or transition",
    )
    return a, t


def audit(root, smoke, require, legacy):
    check(smoke or not legacy, "legacy flags only allowed for smoke")
    seen = set()
    states = {}
    draws = {}
    summary = {}
    for receipt in sorted(root.glob("*/scene-*/attempt-*/receipt.json")):
        path = receipt.parent
        print(path, flush=True)
        task = path.parents[1].name
        r = json.loads(receipt.read_text())
        tid, _, bddl = TASKS[task]
        s, j = r["scene_id"], r["attempt"]
        seed = 912000 + 100 * tid + s
        init = r["init_state"]
        check(
            path == root / task / f"scene-{s:04d}" / f"attempt-{j}"
            and r["task_id"] == tid
            and r["suite"] == ("libero_10" if task == "book" else "libero_goal"),
            "identity",
        )
        check(
            init["task_bddl_sha256"] == bddl
            and init["index"] == (init["count"] - 1) * s // 9,
            "BDDL or start",
        )
        check(
            r["seed"] == seed
            and r["noise_seed"] == 10 * seed + j
            and r["noise_std"] == (0.05 if j else 0),
            "seed",
        )
        rng = np.random.default_rng(r["noise_seed"])
        a, t = segment(path, r, task, rng, legacy)
        y = a["success"]
        check(
            not y[:-1].any() and not (t["terminated"] | t["truncated"])[:-1].any(),
            "early stop",
        )
        check(
            r["first_success_frame"] == (len(y) - 1 if y[-1] else None)
            and r["ever_success"] == bool(y[-1]),
            "stop",
        )
        check(y[-1] or len(y) == (521 if task == "book" else 301), "cap")
        x = np.r_[
            a["qpos"][0], a["qvel"][0], a["target_pos"][0], a["target_rot"][0].ravel()
        ]
        h = sha256(x.tobytes()).hexdigest()
        check(h == r["initial_state_sha256"], "reset hash")
        identity = h, r["initial_frame_sha256"]
        check(states.setdefault(seed, identity) == identity, "reset pairing")
        hashes = list(r["sampling_noise_sha256"])
        check(len(hashes) == (r["steps"] + 49) // 50, "50-action policy draw cadence")
        ext = path / "continuation"
        if ext.exists():
            e = json.loads((ext / "extension.json").read_text())
            check(
                y[-1]
                and e["native_receipt_sha256"] == digest(receipt)
                and e["native_frame"] == len(y) - 1
                and e["frames"] == 41
                and e["episode_id"] == r["episode_id"]
                and e["noise_std"] == r["noise_std"],
                "extension identity",
            )
            b, _ = segment(ext, e, task, rng, legacy)
            for k, v in a.items():
                if k in ("contact_body", "contact_offsets"):
                    continue
                if k in (
                    "body_names",
                    "body_parent",
                    "goal",
                    "target_size",
                    "camera_fovy",
                    "object_body_id",
                    "target_body_id",
                ):
                    check(np.array_equal(v, b[k]), k)
                else:
                    check(np.array_equal(v[-1], b[k][0]), "boundary " + k)
            check(
                np.array_equal(contacts(a, len(y) - 1), contacts(b, 0)),
                "contact overlap",
            )
            hashes += e["sampling_noise_sha256"]
            check(
                len(hashes) == (r["steps"] + 40 + 49) // 50,
                "continuation reused queued policy actions",
            )
        elif require:
            check(not y[-1], "missing extension")
        prev = draws.get(seed, hashes)
        n = min(len(prev), len(hashes))
        check(n and prev[:n] == hashes[:n], "policy draw pairing")
        draws[seed] = max((prev, hashes), key=len)
        seen.add((task, s, j))
        counts = summary.setdefault(task, [0, 0, 0])
        counts[0] += 1
        counts[1] += int(y[-1])
        counts[2] += int(ext.exists())
    check(
        seen
        and (
            smoke
            or seen == {(k, s, j) for k in TASKS for s in range(10) for j in range(3)}
        ),
        "coverage",
    )
    check(
        len({x[0] for x in states.values()})
        == len({x[1] for x in states.values()})
        == len(states)
        == len({x[0] for x in draws.values()}),
        "distinct scenes",
    )
    print("episodes, successes, extensions", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--smoke", action="store_true", help="Allow a partial episode grid")
    p.add_argument("--require-continuation", action="store_true")
    p.add_argument(
        "--legacy-fingers",
        action="store_true",
        help="Check archived shaft-only flags in pre-fix smoke or parity",
    )
    args = p.parse_args()
    audit(args.root, args.smoke, args.require_continuation, args.legacy_fingers)
