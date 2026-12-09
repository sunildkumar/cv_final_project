import numpy as np
import pytest

torch = pytest.importorskip("torch")
from cv_final_project.state_cache import compact, state
from cv_final_project.state_probes import bootstrap, errors, predict, score, solve


def test_world_units_endpoint_and_terminal():
    x = np.arange(96) / 100
    z = dict(
        bowl_pos=np.stack([x, x, x], 1),
        gripper_pos=np.stack([-x, x, x], 1),
        drawer_qpos=-x,
    )
    states = state(z, len(x))
    np.testing.assert_allclose(states[:, 1, -1], -np.arange(15, 96, 16))
    np.testing.assert_allclose(states[4:, 1, 0] - states[:-4, 1, 0], 64)
    np.testing.assert_allclose(states[-1, 0, 3], -80)


def test_grid_keeps_last_tubelet_quadrants():
    x = torch.zeros(1, 8, 16, 16, 1024)
    x[:, -1, :8, :8] = 1
    x[:, -1, 8:, 8:] = 2
    c = compact(x.reshape(1, 2048, 1024))
    np.testing.assert_allclose(c["pooled"], 3 / 32)
    np.testing.assert_allclose(c["grid"].reshape(4, 1024)[:, 0], [1, 0, 0, 2])


def test_ridge_constant_and_scale():
    x = np.array([[-2, 1], [2, 1]], float)
    y = np.array([[1], [5]], float)
    _, model = next(solve(x, y, [1]))
    np.testing.assert_allclose(predict(model, x), [[2], [4]])


def test_distances_motion_and_scene_bootstrap():
    y = np.zeros((2, 7))
    z = np.array([[3, 4, 0, 0, 0, 0, -2], [3, 4, 0, 0, 0, 0, -2]])
    np.testing.assert_array_equal(errors(y, z), [[5, 0, 2], [5, 0, 2]])
    assert score(y, z, z)["drawer_moving_n"] == 2
    np.testing.assert_allclose(bootstrap(y, z, y, np.array([1, 2])), 7 / 3)


def test_release_refuses_wrong_digest_before_reading_sources(tmp_path):
    from cv_final_project.state_release import verify

    path = tmp_path / "plan"
    path.write_text("not even JSON")
    with pytest.raises(ValueError, match="digest mismatch"):
        verify(path, "wrong")


def test_frozen_feature_order_and_privileged_controls():
    from cv_final_project.state_release import baseline, decode

    model = lambda w: dict(w=np.array(w, float).reshape(-1, 1), b=np.zeros(1))
    models = dict(
        current=model([2]), direct=model([3]), refit=model([4]), concat=model([5, 6])
    )
    got = decode(models, np.array([[1]]), np.array([[2]]), np.array([[3]]))
    assert {k: float(v[0, 0]) for k, v in got.items()} == dict(
        current=2, copy=2, oracle=4, direct=3, forecast=6, refit=12, concat=23
    )
    b = baseline(
        dict(bias=[4], time={"15": [5]}),
        [15, 31],
        np.array([[15], [15]]),
        np.zeros((2, 1)),
    )
    np.testing.assert_allclose(b["velocity"], 79)
    np.testing.assert_array_equal(b["time"], [[5], [4]])


def test_visual_hidden_is_pre_delta_and_excludes_cls():
    from cv_final_project.state_hidden import features
    from cv_final_project.raw_tokens import TokenHead

    torch.manual_seed(42)
    x = torch.randn(2, 4, 8)
    for aux in (False, True):
        model = TokenHead(auxiliary=aux, width=8, heads=2).eval()
        z, y = features(model, x)
        assert z.shape == x.shape and not model.norm._forward_hooks
        if aux:
            torch.testing.assert_close(y, x + model.delta(z))
        else:
            assert y is None


def test_matched_hidden_contrasts_use_same_feature_and_concat():
    from cv_final_project.state_compare import contrasts

    y = np.zeros((2, 7))
    values = {
        "one/grid/direct": y,
        "zero/grid/current_hidden": y,
        "one/grid/current_hidden": y + 1,
        "one/grid/concat": y + 1,
    }
    out = contrasts(y, np.array([0, 1]), values)
    assert out["one/grid/current_hidden vs zero/grid/current_hidden"][0] > 0
    np.testing.assert_array_equal(out["one/grid/current_hidden vs one/grid/concat"], 0)
