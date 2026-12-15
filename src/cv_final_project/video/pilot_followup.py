"""Conditional physical follow-up. No continuation frame enters forecast support."""

import numpy as np
from .pilot_events import analyze

FIELDS = (
    "object_pos",
    "object_rot",
    "left_contact",
    "right_contact",
    "predicates",
    "target_contact",
    "success",
    "support_contact",
    "qpos",
    "qvel",
)


def followup(native, extension, axis):
    if not native["success"][-1] or len(extension["success"]) != 41:
        raise ValueError("expected native success and 40 further samples")
    joined = {}
    for k in FIELDS:
        a, b = native[k], extension[k]
        if len(b) != 41 or not np.array_equal(a[-1], b[0]):
            raise ValueError(f"misaligned continuation {k}")
        joined[k] = np.concatenate([a, b[1:]])
    if not np.array_equal(joined["predicates"][:, 0], joined["success"]):
        raise ValueError("continuation predicate mismatch")
    args = [joined[k] for k in FIELDS[:8]]
    args[4] = args[4][:, 0]
    facts = analyze(*args, axis)
    status = extension["success"]
    end = len(native["success"]) - 1

    def relative(k):
        v = facts["events"].get(k, {}).get("onset")
        return None if v is None else v - end

    return dict(
        retained_end=bool(status[-1]),
        retained_always=bool(status.all()),
        loss_then_return=bool((np.diff(status.astype(int)) > 0).any()),
        finger_end=bool(
            extension["left_contact"][-1] or extension["right_contact"][-1]
        ),
        target_end=bool(extension["target_contact"][-1]),
        stable_end=facts["terminal_settled"],
        target_rest_end=facts["terminal_target_rest"],
        ever_settled=facts["events"]["settle"]["status"] == "observed",
        first_settle_relative=relative("settle"),
        first_release_relative=relative("release"),
        first_tip_relative=relative("tip"),
    )
