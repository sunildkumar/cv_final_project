"""Frozen frame-level definitions for lifted grasp, release and bottle placement."""

import numpy as np

FPS = 20
RELEASE_LOOKAHEAD = 120
FUTURE_FRAMES = 80
LABEL_FRAMES = 40
STABILITY_FRAMES = 10


def onset(mask, length, start=0):
    """Return the first frame of a confirmed run, with confirmation at +length-1."""
    if len(mask) - start < length:
        return None
    windows = np.lib.stride_tricks.sliding_window_view(mask[start:], length)
    hits = np.flatnonzero(windows.all(axis=1))
    return start + int(hits[0]) if len(hits) else None


def grasp_release(z, left, right):
    grasp = onset(left & right & (z >= z[0] + .03 - 1e-12), 3)
    release = None if grasp is None else onset(~(left | right), 3, grasp + 2)
    return grasp, release


def stop_after_native(rows, native_end):
    z = np.asarray([r["object_pos"][2] for r in rows])
    left = np.asarray([r["left_contact"] for r in rows])
    right = np.asarray([r["right_contact"] for r in rows])
    grasp, release = grasp_release(z, left, right)
    j = len(rows) - 1
    if grasp is None:
        return True
    if release is not None:
        return j >= release + FUTURE_FRAMES
    return j >= native_end + RELEASE_LOOKAHEAD


def degrees(cos):
    return np.rad2deg(np.arccos(np.clip(cos, -1, 1)))


def label(a):
    pos = a["object_pos"]
    rot = a["object_rot"]
    left, right = a["left_contact"], a["right_contact"]
    grasp, release = grasp_release(pos[:, 2], left, right)
    tilt = degrees(rot[:, 2, 2])
    end = None if release is None else release + LABEL_FRAMES
    good = None
    tip = None
    if release is not None:
        tip = onset(tilt >= 60 - 1e-10, 3, release)
    if grasp is None:
        status = "missed_lifted_grasp"
    elif release is None:
        status = "release_censored"
    elif end >= len(pos):
        status = "assessment_censored"
    else:
        i = slice(end + 1 - STABILITY_FRAMES, end + 1)
        p, r = pos[i], rot[i]
        free = ~(left | right)
        supported = a["target_contact"] & a["success"]
        distance = np.linalg.norm(p[:, None] - p[None, :], axis=-1)
        rotation = degrees((np.einsum("aij,bij->ab", r, r) - 1) / 2)
        good = bool(np.all(free[i] & supported[i] & (tilt[i] < 30))
                    and distance.max() <= .01 + 1e-12
                    and rotation.max() <= 10 + 1e-10)
        if good:
            status = "stable_upright"
        elif tilt[end] >= 60 - 1e-10 and tip is not None and tip + 2 <= end:
            status = "tip"
        elif free[end] and not supported[end]:
            status = "off_target_drop"
        else:
            status = "unstable_placement"
    return dict(grasp_frame=grasp, release_frame=release,
                release_confirmation_frame=None if release is None else release + 2,
                release_s=None if release is None else release / FPS,
                assessment_frame=end, upright_supported_at_2s=good,
                label_status=status, post_release_tip_frame=tip,
                tilt_at_assessment_deg=None if end is None or end >= len(tilt)
                else float(tilt[end]))
