"""Reconstruct bottle contacts, fallbacks and signed actions from raw telemetry."""

import argparse
from itertools import combinations, groupby
import json
from pathlib import Path

import numpy as np


def first_three(flags):
    start = 0
    for value, values in groupby(flags):
        count = sum(1 for _ in values)
        if value and count >= 3:
            return start
        start += count
    return None


def reconstruct(a):
    names = list(a["body_names"])
    def tree(root):
        members = set()
        for body in range(len(names)):
            ancestor = body
            while ancestor and ancestor != root:
                ancestor = a["body_parent"][ancestor]
            if ancestor == root:
                members.add(body)
        return members

    bottle = tree(int(a["object_body_id"]))
    left = tree(names.index("gripper0_leftfinger"))
    right = tree(names.index("gripper0_rightfinger"))
    cabinet = tree(int(a["target_body_id"]))
    contacts = []
    for start, end in zip(a["contact_offsets"][:-1], a["contact_offsets"][1:], strict=True):
        others = [j for pair in a["contact_body"][start:end]
                  for i, j in (pair, pair[::-1]) if i in bottle and j not in bottle]
        contacts.append(tuple(any(j in tree_set for j in others)
                              for tree_set in (left, right, cabinet)))
    return np.asarray(contacts).T


def verify(row, a, t):
    left, right, cabinet = reconstruct(a)
    for signal, key in zip((left, right, cabinet),
                           ("left_contact", "right_contact", "target_contact"), strict=True):
        if not np.array_equal(signal, a[key]):
            raise ValueError(f"raw contact mismatch for {key}")
    pos = a["object_pos"]
    rot = a["object_rot"]
    thumb = left | right
    lift = pos[:, 2] >= pos[0, 2] + .03 - 1e-12
    grasp = first_three(lift & left & right)
    release = None if grasp is None else first_three(~thumb[grasp + 2:])
    if release is not None:
        release += grasp + 2
    if (grasp, release) != (row["grasp_frame"], row["release_frame"]):
        raise ValueError("raw grasp/release mismatch")
    expected = None
    if release is not None:
        if row["last_frame"] < release + 80:
            raise ValueError("release lacks full future footage")
        timeline = range(release + 31, release + 41)
        expected = all(not thumb[i] and cabinet[i] and a["predicates"][i].item()
                       and rot[i, 2, 2] > np.cos(np.deg2rad(30)) for i in timeline)
        expected &= all(
            np.linalg.norm(pos[i] - pos[j]) <= .01 + 1e-12
            and np.trace(rot[i].T @ rot[j]) >= 1 + 2 * np.cos(np.deg2rad(10 + 1e-10))
            for i, j in combinations(timeline, 2)
        )
    if expected != row["upright_supported_at_2s"]:
        raise ValueError("raw endpoint mismatch")
    rng = np.random.default_rng(row["noise_seed"])
    expected_actions = t["proposed_actions"].astype(np.float32)
    if row["noise_std"]:
        expected_actions[:, :6] += rng.normal(0, row["noise_std"], expected_actions[:, :6].shape)
        expected_actions[:, :6] = np.clip(expected_actions[:, :6], -1, 1)
    if not np.array_equal(expected_actions, t["actions"]):
        raise ValueError("paired action intervention differs from seed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    n = 0
    for line in args.manifest.read_text().splitlines():
        row = json.loads(line)
        directory = (args.manifest.parent / row["video_path"]).parent
        with np.load(directory / "observables.npz") as a, np.load(directory / "full-trajectory.npz") as t:
            try:
                verify(row, a, t)
            except ValueError as exc:
                raise ValueError(f"{row['episode_id']}: {exc}") from exc
        n += 1
    if not n:
        raise ValueError("empty manifest")
    print(f"Verified raw contact ancestry, lifted grasp, release, endpoint, footage and actions on {n} episodes")


if __name__ == "__main__":
    main()
