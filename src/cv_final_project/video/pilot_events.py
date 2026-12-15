"""Frame-aligned, retrospective labels. Never feed confirmation frames to a predictor."""

from dataclasses import asdict, dataclass, replace
import numpy as np


@dataclass(frozen=True)
class Event:
    status: str
    onset: int | None = None
    confirmed: int | None = None
    eligible_from: int = 0
    uncertain_from: int | None = None
    brief: bool = False


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def sustained(mask, length=3, after=None):
    if after is not None and after.confirmed is None:
        return Event("ineligible")
    start = 0 if after is None else after.confirmed
    segments = runs(mask)
    brief = False
    for a, b in segments:
        a = max(a, start)
        if b <= a:
            continue
        if b - a >= length:
            return Event("observed", a, a + length - 1, start, brief=brief)
        if b == len(mask):
            return Event("censored", eligible_from=start, uncertain_from=a, brief=brief)
        brief = True
    return Event("absent", eligible_from=start, brief=brief)


def angular(cos):
    return np.rad2deg(np.arccos(np.clip(cos, -1, 1)))


def stable(pos, rot):
    distance = np.linalg.norm(pos[:, None] - pos[None, :], axis=-1)
    angles = angular((np.einsum("aij,bij->ab", rot, rot) - 1) / 2)
    return distance.max() <= 0.01 + 1e-12 and angles.max() <= 10 + 1e-10


def settlement(free, pos, rot):
    accepted = []
    unresolved = None
    for a, b in runs(free):
        for i in range(a, b):
            stop = min(b, i + 10)
            if not stable(pos[i:stop], rot[i:stop]):
                continue
            if stop - i == 10:
                accepted.append(i)
            elif b == len(free) and unresolved is None:
                unresolved = i
    if accepted:
        i = accepted[0]
        return Event("observed", i, i + 9), accepted[-1] == len(free) - 10
    if unresolved is not None:
        return Event("censored", uncertain_from=unresolved), False
    return Event("absent", brief=bool(free.any())), False


def support(event, n, h):
    # First-event risk set. Eligibility must already be knowable at cutoff.
    cuts = np.arange(15, n - 1, 16)
    cuts = cuts[cuts >= event.eligible_from]
    if event.status in ("ineligible", "ambiguous"):
        cuts = cuts[:0]
    end = event.onset if event.onset is not None else event.uncertain_from
    if end is None:
        end = n
    neg = cuts[(cuts + h < end) & (cuts + h < n)]
    lead = (
        []
        if event.onset is None
        else [int(event.onset - t) for t in cuts if 0 < event.onset - t <= h]
    )
    return dict(
        positive=len(lead),
        negative=len(neg),
        negative_cutoffs=neg.tolist(),
        positive_cutoffs=[event.onset - x for x in lead],
        advance=sum(x >= 16 for x in lead),
        lead_frames=lead,
    )


def analyze(pos, rot, left, right, placed, target, native, other, axis=None):
    n = len(pos)
    if (
        n < 2
        or pos.shape != (n, 3)
        or rot.shape != (n, 3, 3)
        or not np.isfinite(pos).all()
    ):
        raise ValueError("invalid poses")
    if not np.allclose(
        rot.transpose(0, 2, 1) @ rot, np.eye(3), atol=1e-5
    ) or not np.allclose(np.linalg.det(rot), 1):
        raise ValueError("invalid rotation")
    for mask in (left, right, placed, target, native, other):
        if mask.shape != (n,) or mask.dtype.kind != "b":
            raise ValueError("expected frame-aligned booleans")
    bilateral = left & right
    untouched = ~(left | right)
    free = placed & untouched
    grasp = sustained(bilateral)
    lift = sustained(pos[:, 2] >= pos[0, 2] + 0.03 - 1e-12)
    release = sustained(untouched, after=grasp)
    settle, terminal = settlement(free, pos, rot)
    events = dict(
        grasp=grasp,
        lift=lift,
        release=release,
        native=sustained(native, 1),
        placement=sustained(placed, 1),
        target_contact=sustained(target, 1),
        released_placement=sustained(free, 1),
        settle=settle,
    )
    events["target_rest"], target_terminal = settlement(target & untouched, pos, rot)
    if release.confirmed is None:
        events["post_release_rest"] = Event("ineligible")
    else:
        mask = (target | other) & untouched & (np.arange(n) >= release.confirmed)
        rest, _ = settlement(mask, pos, rot)
        events["post_release_rest"] = replace(rest, eligible_from=release.confirmed)
    if axis is not None:
        direction = rot @ np.asarray(axis)
        if not np.allclose(np.linalg.norm(direction, axis=1), 1):
            raise ValueError("expected unit axis")
        tilt = angular(direction @ direction[0])
        tip = sustained(tilt >= 60 - 1e-10)
        events.update(tip=tip, recovery=sustained(tilt < 30 - 1e-10, after=tip))
    count = 0
    cursor = release
    while cursor.confirmed is not None:
        again = sustained(bilateral, after=cursor)
        if again.confirmed is None:
            break
        count += 1
        cursor = sustained(untouched, after=again)
    return dict(
        events={
            k: {
                **asdict(v),
                "support": {str(h): support(v, n, h) for h in (16, 32, 64)},
            }
            for k, v in events.items()
        },
        unilateral_frames=int(np.count_nonzero(left ^ right)),
        bilateral_frames=int(bilateral.sum()),
        brief_bilateral_runs=sum(b - a < 3 for a, b in runs(bilateral)),
        lift_with_prior_grasp=grasp.confirmed is not None
        and lift.confirmed is not None
        and grasp.confirmed <= lift.confirmed,
        regrasps=count,
        terminal_settled=terminal,
        terminal_target_rest=target_terminal,
        placement_lost=bool(np.any(np.diff(placed.astype(int)) < 0)),
        settled_then_lost=settle.confirmed is not None
        and bool((~placed[settle.confirmed :]).any()),
        max_rotation_deg=float(
            angular((np.einsum("aij,ij->a", rot, rot[0]) - 1) / 2).max()
        ),
    )
