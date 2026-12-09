"""Reconstruct native prefix risk sets by explicit forward scans."""

import argparse, json
from pathlib import Path
import numpy as np


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def quiet(p, r):
    for i in range(1, len(p)):
        if np.any(np.linalg.norm(p[:i] - p[i], axis=1) > 0.01 + 1e-12):
            return False
        rotations = r[:i] @ r[i].T
        if np.any(
            np.trace(rotations, axis1=1, axis2=2)
            < 1 + 2 * np.cos(np.deg2rad(10)) - 1e-12
        ):
            return False
    return True


def scan(a, book):
    p, r = a["object_pos"], a["object_rot"]
    n = len(p)
    found = {}

    def event(key, mask, count=3, parent=None):
        start = found[parent][2] if parent else 0
        if start is None:
            found[key] = ("ineligible", None, None, 0, None)
            return
        for i in np.flatnonzero(mask):
            if i < start:
                continue
            j = min(i + count, n)
            if mask[i:j].all() and (count != 10 or quiet(p[i:j], r[i:j])):
                found[key] = (
                    ("observed", i, j - 1, start, None)
                    if j - i == count
                    else ("censored", None, None, start, i)
                )
                return
        found[key] = ("absent", None, None, start, None)

    l, h = a["left_contact"], a["right_contact"]
    free = ~(l | h)
    goal, target = a["success"], a["target_contact"]
    event("grasp", l & h)
    event("lift", p[:, 2] - p[0, 2] >= 0.03 - 1e-12)
    event("release", free, parent="grasp")
    for name, mask in [
        ("native", goal),
        ("placement", goal),
        ("target_contact", target),
        ("released_placement", goal & free),
    ]:
        event(name, mask, 1)
    event("settle", goal & free, 10)
    event("target_rest", target & free, 10)
    event("post_release_rest", (target | a["support_contact"]) & free, 10, "release")
    if not book:
        dot = r[:, :, 2] @ r[0, :, 2]
        event("tip", dot <= 0.5 + 1e-12)
        event("recovery", dot > np.sqrt(0.75) + 1e-12, parent="tip")
    return found


def corrected(a, legacy):
    from audit_three_geometry import flags

    original = flags(a, legacy)
    actual = flags(a, False)
    for i, k in enumerate(("left_contact", "right_contact"), 2):
        check(np.array_equal(original[i], a[k]), k)
        a[k] = actual[i]
    return a


def verify(row, path, legacy):
    with np.load(path / "observables.npz") as f:
        a = corrected(dict(f), legacy)
    n = len(a["success"])
    for key, values in scan(a, row["task"] == "book").items():
        e = row["events"][key]
        check(
            tuple(
                e[k]
                for k in (
                    "status",
                    "onset",
                    "confirmed",
                    "eligible_from",
                    "uncertain_from",
                )
            )
            == values,
            key,
        )
        status, onset, _, start, unknown = values
        for horizon in (16, 32, 64):
            pos, neg = [], []
            for t in range(15, n - 1, 16):
                if t < start or status in ("ineligible", "ambiguous"):
                    continue
                if onset is not None and t < onset <= t + horizon:
                    pos.append(t)
                elif (
                    t + horizon < n
                    and (onset is None or t + horizon < onset)
                    and (unknown is None or t + horizon < unknown)
                ):
                    neg.append(t)
            s = e["support"][str(horizon)]
            check(
                pos == s["positive_cutoffs"]
                and neg == s["negative_cutoffs"]
                and sum(onset - t >= 16 for t in pos) == s["advance"],
                key,
            )
    if row["followup"]:
        with np.load(path / "continuation/observables.npz") as f:
            b = corrected(dict(f), legacy)
        y = b["success"]
        free = y & ~(b["left_contact"] | b["right_contact"])
        stable = [
            free[i : i + 10].all()
            and quiet(b["object_pos"][i : i + 10], b["object_rot"][i : i + 10])
            for i in range(len(y) - 9)
        ]
        for k, v in dict(
            retained_end=y[-1],
            retained_always=y.all(),
            stable_end=stable[-1],
            ever_settled=any(stable),
            first_settle_relative=stable.index(True) if any(stable) else None,
        ).items():
            check(row["followup"][k] == v, k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("events", type=Path)
    parser.add_argument(
        "--legacy-fingers",
        action="store_true",
        help="Validate archived shaft-only flags and include tips when scoring",
    )
    args = parser.parse_args()
    rows = list(map(json.loads, args.events.read_text().splitlines()))
    paths = [args.root / r["relative_path"] for r in rows]
    check(
        len(set(paths)) == len(rows) > 0
        and {p.parent for p in args.root.glob("*/scene-*/attempt-*/receipt.json")}
        == set(paths),
        "event coverage",
    )
    for row, path in zip(rows, paths, strict=True):
        verify(row, path, args.legacy_fingers)
    print("verified", len(rows))
