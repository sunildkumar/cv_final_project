"""Exploratory bottle timing on native and separately marked follow-up frames."""

import argparse, csv, json
from pathlib import Path
import numpy as np
from .pilot_events import angular, sustained, support, settlement
from .pilot_event_report import finger_contacts


def timing(a, n):
    axis = a["object_rot"][:, :, 2]
    tilt = angular(axis @ axis[0])
    touch = a["left_contact"] | a["right_contact"]
    grasp = sustained(a["left_contact"] & a["right_contact"])
    release = sustained(~touch, after=grasp)
    tip = sustained(tilt >= 60 - 1e-10)
    _, upright = settlement(
        (tilt < 30) & a["success"] & a["target_contact"] & ~touch,
        a["object_pos"],
        a["object_rot"],
    )
    t = tip.onset
    r = release.onset
    phase = tip.status
    if t is not None:
        if grasp.confirmed is None or t < grasp.confirmed:
            phase = "before_confirmed_grasp"
        elif touch[t]:
            phase = "finger_contact"
        elif r is None or t < r:
            phase = "uncertain_separation"
        elif tilt[r] >= 60 - 1e-10:
            phase = "already_tipped_at_separation"
        else:
            phase = "new_after_separation"

    def offset(start):
        return None if start is None or t is None else (t - start) / 20

    native = n - 1 if a["success"][n - 1] else None
    row = dict(
        native=native,
        grasp=grasp.onset,
        release=r,
        release_confirmed=release.confirmed,
        release_status=release.status,
        tip=t,
        tip_confirmed=tip.confirmed,
        phase=phase,
        contact_at_tip=None if t is None else bool(touch[t]),
        contact_after_release=None if r is None else bool(touch[r + 3 :].any()),
        tilt_at_release=None if r is None else round(float(tilt[r]), 2),
        tilt_at_native=None if native is None else round(float(tilt[native]), 2),
        max_tilt=round(float(tilt.max()), 2),
        end_tilt=round(float(tilt[-1]), 2),
        stable_upright_end=upright,
        tip_from_release_s=offset(r),
        tip_from_release_confirmation_s=offset(release.confirmed),
        tip_from_native_s=offset(native),
        observed_after_release_s=None if r is None else (len(tilt) - 1 - r) / 20,
    )
    for h in (16, 32, 40):
        if r is None or (t is not None and t <= r):
            label = "ineligible"
        elif t is not None and t <= r + h:
            label = "positive"
        elif r + h >= len(tilt) or (
            tip.uncertain_from is not None and tip.uncertain_from <= r + h
        ):
            label = "censored"
        else:
            label = "negative"
        row[f"within_{h}_frames_of_separation"] = label
    for h in (16, 32, 64):
        cuts = support(tip, len(tilt), h)["positive_cutoffs"]
        cuts = [c for c in cuts if c < n - 1]
        row[f"native_cutoffs_{h}"] = ",".join(map(str, cuts))
        row[f"advance_{h}"] = any(t - c >= 16 for c in cuts)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    records = []
    for row in map(json.loads, (args.out / "events.jsonl").read_text().splitlines()):
        if row["task"] != "bottle":
            continue
        d = args.root / row["relative_path"]
        with np.load(d / "observables.npz") as f:
            a = finger_contacts(f)
        if row["followup"]:
            with np.load(d / "continuation/observables.npz") as f:
                b = finger_contacts(f)
            for k in (
                "object_pos",
                "object_rot",
                "left_contact",
                "right_contact",
                "target_contact",
                "success",
            ):
                if not np.array_equal(a[k][-1], b[k][0]):
                    raise ValueError(k)
                a[k] = np.concatenate([a[k], b[k][1:]])
        records.append(dict(episode_id=row["episode_id"], **timing(a, row["frames"])))
    with (args.out / "bottle-timing.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    main()
