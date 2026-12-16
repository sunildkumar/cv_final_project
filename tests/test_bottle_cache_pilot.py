import numpy as np
import pytest

pytest.importorskip("torch")

from cv_final_project.bottle_cache_pilot import diagnostics, spatial_bins, states


def test_bins_keep_spatial_layout_and_mean():
    grid = np.zeros((1, 8, 16, 16, 1), dtype=np.float16)
    grid[:, :, 4:8, 8:12] = 1
    bins = spatial_bins(grid.reshape(1, 2048, 1))
    np.testing.assert_array_equal(bins[0, :, 0], np.eye(16)[6])
    assert bins.mean() == grid.mean()


def test_physical_targets_use_clip_end():
    obs = dict(sim_time=np.arange(3) / 20, object_pos=np.diag([0., 0., .04]),
               object_rot=np.broadcast_to(np.eye(3), (3, 3, 3)),
               gripper_pos=np.ones((3, 3)), gripper_opening=np.zeros(3))
    for key in ("left_contact", "right_contact", "target_contact", "success"):
        obs[key] = np.ones(3, dtype=bool)
    assert states(obs, [1, 2], 3)["grasped"].tolist() == [False, True]
    with pytest.raises(ValueError, match="timing"):
        states(obs, [1], 4)


def test_diagnostics_reject_scene_leakage():
    data = dict(current=np.eye(3), future=np.eye(3), group_id=np.array([1, 1, 2]),
                split=np.array(["train", "validation", "validation"]))
    with pytest.raises(ValueError, match="overlapping"):
        diagnostics(data)
