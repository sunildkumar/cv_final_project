from copy import deepcopy

import pytest

from cv_final_project.video.bottle_dynamics_cache import plan_role
from cv_final_project.video.bottle_oracle_cache import CAMERA, plan_membership


def collection():
    rows = []
    for group in range(20):
        for label in (False, True, None):
            episode = f"{group:02d}-{label}"
            rows.append({
                "episode_id": episode, "group_id": f"scene-{group:02d}",
                "video_path": f"{episode}.mp4", "video_sha256": "0" * 64,
                "fps": 20, "camera": CAMERA, "initial_state_sha256": f"{group:064x}",
                "plan_sha256": "1" * 64, "release_frame": 60 if label is not None else None,
                "grasp_frame": 40 if label is not None else None, "first_frame": 0,
                "last_frame": 100, "frames_total": 101, "upright_supported_at_2s": label,
            })
    return rows


def test_dense_unlabeled_attempts_and_exact_oracle_endpoints_use_disjoint_scene_roles():
    rows = collection()
    oracle = plan_membership(rows)
    dev = plan_role(rows, oracle, "development", 2)
    test = plan_role(rows, oracle, "test", 1)
    assert len(dev["episodes"]) == 51
    assert len(test["episodes"]) == 6
    assert not {e["group_id"] for e in dev["episodes"]} & {e["group_id"] for e in test["episodes"]}
    missed = next(e for e in dev["episodes"] if e["grasp_frame"] is None)
    assert missed["current_ends"] == [15, 35, 55]
    assert missed["future_ends"] == [55, 75, 95]
    assert missed["dense_indices"] == [0, 1, 2]
    assert missed["evaluation_indices"] == []
    for episode in dev["episodes"] + test["episodes"]:
        if episode["split"] == "test":
            assert episode["dense_indices"] == []
        if episode["label"] is not None:
            indices = episode["evaluation_indices"]
            assert [episode["current_ends"][i] for i in indices] == [56, 52, 44, 28, 20]
            assert [episode["future_ends"][i] for i in indices] == [96, 92, 84, 68, 60]


def test_oracle_frame_mismatch_and_cross_role_smoke_are_rejected():
    rows = collection()
    oracle = plan_membership(rows)
    wrong = deepcopy(oracle)
    next(e for e in wrong["episodes"] if e["split"] == "train")["ranges"][0][0][0] -= 1
    with pytest.raises(ValueError, match="comparison row identity mismatch"):
        plan_role(rows, wrong, "development", 1)
    with pytest.raises(ValueError, match="development-only smoke"):
        plan_role(rows, oracle, "test", 1, smoke=True)
