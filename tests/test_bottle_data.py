import numpy as np
import pytest

from cv_final_project.video import bottle_outcomes as o
from cv_final_project.video.bottle_data import full_video_check, make_plan, expected_identity
from cv_final_project.video.server import write_rgb_video


def trace(n=120):
    pos = np.zeros((n, 3))
    pos[10:, 2] = .04
    touch = np.zeros(n, dtype=bool)
    touch[10:30] = True
    return dict(object_pos=pos, object_rot=np.broadcast_to(np.eye(3), (n, 3, 3)).copy(),
                left_contact=touch, right_contact=touch.copy(),
                target_contact=np.ones(n, dtype=bool), success=np.ones(n, dtype=bool))


def test_release_onset_and_four_second_footage():
    a = trace()
    row = o.label(a)
    assert row["grasp_frame"] == 10
    assert row["release_frame"] == 30
    assert row["release_confirmation_frame"] == 32
    assert row["assessment_frame"] == 70
    assert row["upright_supported_at_2s"] is True
    rows = [{k: value[i] for k, value in a.items()} for i in range(120)]
    assert not o.stop_after_native(rows[:110], 40)
    assert o.stop_after_native(rows[:111], 40)


@pytest.mark.parametrize("case,expected", [
    ("unilateral", "missed_lifted_grasp"),
    ("held", "release_censored"),
    ("short", "assessment_censored"),
    ("drop", "off_target_drop"),
    ("tip", "tip"),
    ("translate", "unstable_placement"),
    ("brief_tip", "stable_upright"),
    ("regrasp", "unstable_placement"),
])
def test_outcomes(case, expected):
    a = trace(40 if case == "short" else 120)
    if case == "unilateral":
        a["right_contact"][:] = False
    if case == "held":
        a["left_contact"][30:] = True
    if case == "drop":
        a["target_contact"][60:] = False
    if case in ("tip", "brief_tip"):
        start, end = (65, 75) if case == "tip" else (34, 35)
        a["object_rot"][start:end] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    if case == "translate":
        a["object_pos"][69:, 0] = .011
    if case == "regrasp":
        a["left_contact"][70] = True
    assert o.label(a)["label_status"] == expected


def test_video_checks_independent_frames_and_pts(tmp_path):
    rgb = np.random.default_rng(17).integers(0, 256, (8, 32, 32, 3), dtype=np.uint8)
    intra = tmp_path / "intra.mp4"
    write_rgb_video(intra, rgb, 20, intra_only=True)
    full_video_check(intra, 8, 20)
    with pytest.raises(ValueError):
        full_video_check(intra, 7, 20)
    inter = tmp_path / "inter.mp4"
    write_rgb_video(inter, np.repeat(rgb[:1], 8, axis=0), 20)
    with pytest.raises(ValueError, match="inter frame"):
        full_video_check(inter, 8, 20)


def test_production_is_disjoint_from_smoke():
    prod, smoke = make_plan(False), make_plan(True)
    a, b, c = (expected_identity(prod, 0, i) for i in (0, 1, 2))
    assert len({a["group_id"], b["group_id"], c["group_id"]}) == 1
    assert a["seed"] == c["seed"] != b["seed"]
    assert expected_identity(smoke, 0, 0)["scene_seed"] != a["scene_seed"]
    assert prod.scene_count * len(prod.noise_sds) == 1000
