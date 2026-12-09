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
