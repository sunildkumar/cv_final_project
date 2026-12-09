"""Descriptive training/validation checks. Simulator events are not failure annotations."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from .scene_curves import permitted, digest, require, average_precision


def report(root, labels, manifest):
    by_id = {r["episode_id"]: r for r in permitted(labels)}
    counts = defaultdict(Counter)
    clock = defaultdict(list)
    validation = []
    outcomes = defaultdict(set)
    for r in permitted(manifest):
        e, split = r["episode_id"], r["split"]
        path = root / e.split("/", 1)[1]
        receipt = json.loads((path / "receipt.json").read_text())
        require(digest(path / "observables.npz") == receipt["observables_sha256"], e)
        c = counts[split]
        good = r["first_success_frame"] is not None
        outcomes[split, r["scene_id"]].add(good)
        with np.load(path / "observables.npz") as data:
            inside, closed = data["bowl_in_drawer"], data["drawer_closed"]
        c["success" if good else "timeout"] += 1
        c["success_close_before_inside" if good else "timeout_close_before_inside"] += (
            int((closed & ~inside).any())
        )
        onset = None
        if not good:
            a = by_id[e]
            onset = a["onset_frame"]
            c["unresolved" if onset is None else "resolved"] += 1
            if onset is None:
                continue
            c["confidence_" + a["confidence"]] += 1
            c["whole_second"] += int(a["onset"] % 1 == 0)
            changes = np.flatnonzero(np.diff(inside) | np.diff(closed)) + 1
            c["predicate_transition_within_0.8s"] += int(
                (np.abs(changes - onset) <= 16).any()
            )
            c["first_inside_after_onset"] += int(
                inside.any() and np.argmax(inside) > onset
            )
            c["never_inside"] += int(not inside.any())
            c["never_closed"] += int(not closed.any())
            c["no_preonset_cutoff"] += int(onset <= 15)
        for t in range(15, r["frames"] - 1, 16):
            y = int(onset is not None and t + 64 >= onset)
            observed = t + 64 < r["frames"]
            before = good or t < onset
            if split == "train" and observed:
                clock[t].append(y)
            elif split == "val":
                validation.append((t, y, observed, before))
    for (split, _), values in outcomes.items():
        counts[split]["mixed_scenes"] += int(len(values) == 2)
    for mode in ("observed", "active"):
        for subset in ("all", "before"):
            pairs = [
                (y, (sum(clock[t]) + 1) / (len(clock[t]) + 2))
                for t, y, valid, pre in validation
                if (valid or mode == "active") and (pre or subset == "all")
            ]
            y, s = zip(*pairs)
            counts["clock"][mode + "_" + subset] = dict(
                n=len(y), prevalence=float(np.mean(y)), ap=average_precision(y, s)
            )
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "labels", "manifest"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    report(a.root, a.labels, a.manifest)
