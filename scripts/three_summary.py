"""Summarize a complete, independently audited paired pilot by native start."""

from pathlib import Path
import argparse
import json
import numpy as np


def summarize(root, task):
    rows = []
    for scene in range(10):
        attempts = []
        for j in range(3):
            d = root / task / f"scene-{scene:04d}" / f"attempt-{j}"
            r = json.loads((d / "receipt.json").read_text())
            if (
                r["scene_id"] != scene
                or r["attempt"] != j
                or r["noise_std"] != (0.05 if j else 0)
            ):
                raise ValueError(d)
            with np.load(d / "observables.npz") as a:
                touch = a["left_contact"] | a["right_contact"]
                released = bool(r["ever_success"] and not touch[-1])
                contact = bool(touch.any())
            retained = False
            if r["ever_success"]:
                with np.load(d / "continuation/observables.npz") as b:
                    retained = bool(b["success"][-1])
            attempts.append(
                [r["ever_success"], contact, released, retained, r["steps"]]
            )
        rows.append(attempts)
    a = np.asarray(rows, dtype=int)
    return dict(
        columns=[
            "success",
            "any_finger",
            "success_without_terminal_finger",
            "success_and_predicate_at_plus_2s",
            "steps",
        ],
        clean=a[:, 0].sum(0).tolist(),
        noisy=a[:, 1:].sum((0, 1)).tolist(),
        mixed_starts=int((np.ptp(a[:, :, 0], axis=1) > 0).sum()),
        native_by_start=a[:, :, 0].tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    print(
        json.dumps(
            {t: summarize(args.root, t) for t in ("bowl", "bottle", "book")}, indent=2
        )
    )
