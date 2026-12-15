import numpy as np
import pytest
from cv_final_project.video.pilot_events import analyze, settlement, support, sustained
from cv_final_project.video.pilot_event_report import summarize


def inputs(n=80):
    return dict(
        pos=np.zeros((n, 3)),
        rot=np.tile(np.eye(3), (n, 1, 1)),
        **{
            k: np.zeros(n, bool)
            for k in ["left", "right", "placed", "target", "native", "other"]
        },
    )


def test_causal_first_event_and_censoring():
    x = np.zeros(65, bool)
    x[31:35] = True
    e = sustained(x)
    assert (e.onset, e.confirmed) == (31, 33)
    assert support(e, len(x), 16)["lead_frames"] == [16]
    assert not support(e, len(x), 16)["negative"]
    x[:] = False
    x[63:] = True
    c = sustained(x)
    assert c.status == "censored"
    assert support(c, len(x), 16)["negative_cutoffs"] == [15, 31]


def test_release_then_regrasp_and_held_native():
    a = inputs()
    for k in ["left", "right"]:
        a[k][12:21] = True
        a[k][50:] = True
    a["pos"][18:, 2] = 0.03
    a["target"][21:] = True
    a["placed"][-1] = a["native"][-1] = True
    r = analyze(**a)
    e = r["events"]
    assert r["regrasps"] == 1 and r["lift_with_prior_grasp"]
    assert e["release"]["onset"] == 21 and e["release"]["eligible_from"] == 14
    assert e["target_rest"]["confirmed"] == 30
    assert e["settle"]["status"] == "absent"
    assert e["native"]["onset"] == 79
    assert "tip" not in e


def test_stability_requires_whole_window():
    a = inputs(10)
    a["pos"][:, 0] = np.arange(10) * 0.002
    e, last = settlement(np.ones(10, bool), a["pos"], a["rot"])
    assert e.status == "censored" and e.uncertain_from == 4 and not last
    a["pos"][:] = 0
    e, last = settlement(np.ones(10, bool), a["pos"], a["rot"])
    assert last and (e.onset, e.confirmed) == (0, 9)


def test_tilt_and_support_by_scene():
    a = inputs()
    b = analyze(**a, axis=[0, 0, 1])
    a["rot"][32:36] = np.diag([1, -1, -1])
    r = analyze(**a, axis=[0, 0, 1])
    assert r["events"]["tip"]["onset"] == 32
    assert r["events"]["recovery"]["onset"] == 36
    assert b["events"]["release"]["status"] == "ineligible"
    rows = [dict(task="bottle", scene_id=0, **x) for x in (b, r)]
    s = next(
        z for z in summarize(rows) if z["event"] == "tip" and z["horizon_s"] == 1.6
    )
    assert s["mixed_scenes"] == s["matched_scenes"] == 1
    assert s["advance_episodes"] == 1
    a["rot"][0] = 0
    with pytest.raises(ValueError):
        analyze(**a)


def test_followup_boundary_and_return():
    from cv_final_project.video.pilot_followup import followup

    def obs(n):
        a = inputs(n)
        return dict(
            object_pos=a["pos"],
            object_rot=a["rot"],
            left_contact=a["left"],
            right_contact=a["right"],
            predicates=a["native"][:, None],
            success=a["native"],
            target_contact=np.ones(n, bool),
            support_contact=a["other"],
            qpos=a["pos"],
            qvel=a["pos"],
        )

    a, b = obs(20), obs(41)
    a["success"][-1] = True
    b["success"][:] = True
    b["success"][2] = False
    r = followup(a, b, None)
    assert r["loss_then_return"] and r["stable_end"] and not r["retained_always"]
    assert r["first_settle_relative"] == 3
    b["object_pos"][0] = 1
    with pytest.raises(ValueError, match="misaligned"):
        followup(a, b, None)


def test_tip_reconstruction_requires_explicit_legacy_mode():
    from cv_final_project.video.pilot_event_report import finger_contacts

    a = dict(
        body_names=np.array(
            ["world", "gripper0_leftfinger", "tip", "gripper0_rightfinger", "object"]
        ),
        body_parent=np.array([0, 0, 1, 0, 0]),
        object_body_id=4,
        contact_body=np.array([[4, 2], [3, 4]]),
        contact_offsets=np.array([0, 1, 2]),
        left_contact=np.array([False, False]),
        right_contact=np.array([False, True]),
    )
    with pytest.raises(ValueError, match="contact mismatch"):
        finger_contacts(a)
    assert finger_contacts(a, True)["left_contact"].tolist() == [True, False]


def test_bottle_boundary_and_censored_negative():
    from cv_final_project.video.bottle_timing import timing

    a = inputs(40)
    a["left"][5:20] = a["right"][5:20] = True
    obs = dict(
        object_rot=a["rot"],
        object_pos=a["pos"],
        left_contact=a["left"],
        right_contact=a["right"],
        target_contact=~a["target"],
        success=~a["native"],
    )
    r = timing(obs, 19)
    assert r["within_16_frames_of_separation"] == "negative"
    assert r["within_32_frames_of_separation"] == "censored"
    a["rot"][22:] = np.diag([1, -1, -1])
    r = timing(obs, 19)
    assert (
        r["phase"] == "new_after_separation"
        and r["tip_from_release_confirmation_s"] == 0
    )
    assert not r["stable_upright_end"]
