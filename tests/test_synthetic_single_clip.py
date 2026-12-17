import numpy as np
import pytest

from cv_final_project.synthetic_single_clip import aligned_clip


def test_aligned_target_ends_at_coordinate_target():
    observed = np.arange(9, 73, dtype=np.uint8)[None, :, None, None]
    future = np.arange(73, 100, dtype=np.uint8)[None, :, None, None]
    result = aligned_clip(observed, future)
    np.testing.assert_array_equal(result[0, :, 0, 0], np.arange(36, 100))
    with pytest.raises(ValueError, match="27 future frames"):
        aligned_clip(observed, future[:, :-1])


def test_joint_has_matched_xy_initialization_and_auxiliary_gradient():
    torch = pytest.importorskip("torch")
    from cv_final_project.synthetic_single_clip_fit import build_model

    torch.manual_seed(2026)
    direct = build_model("direct", pretrained=False).to("cpu")
    torch.manual_seed(2026)
    joint = build_model("joint", pretrained=False).to("cpu")
    inputs = torch.ones((2, 1024), device="cpu")
    xy_direct, direct_future = direct(inputs)
    xy_joint, joint_future = joint(inputs)
    assert direct_future is None
    assert joint_future.shape == (2, 1024)
    torch.testing.assert_close(xy_direct, xy_joint, atol=0, rtol=0)
    joint_future.square().mean().backward()
    assert torch.count_nonzero(joint.shared[0].weight.grad) > 0
    assert joint.xy.weight.grad is None


def test_persistence_and_paired_bootstrap():
    pytest.importorskip("torch")
    from cv_final_project.synthetic_single_clip_fit import bootstrap_paired, persistence

    images = np.zeros((2, 3, 6, 8), dtype=np.uint8)
    images[0, :, 2, 5] = 255
    images[1, :, 4, 3:5] = 255
    np.testing.assert_array_equal(persistence(images), [[5, 2], [3.5, 4]])
    assert bootstrap_paired(np.array([-2.0, -2.0]), draws=300) == [-2.0, -2.0]
