import json

import numpy as np
import pytest
torch = pytest.importorskip("torch")

from cv_final_project.bottle_physical import digest, errors, fit_probes, probe, read_states, summary


def test_align_telemetry_to_matched_endpoints_and_check_receipt(tmp_path):
    video = tmp_path / "full.mp4"
    frames = 56
    positions = np.zeros((frames, 3), dtype=np.float32)
    positions[:, 0] = np.arange(frames) / 100
    positions[55, 2] = 0.05
    grasp = np.arange(frames) == 55
    telemetry = tmp_path / "observables.npz"
    np.savez(telemetry, sim_time=np.arange(frames) / 20, object_pos=positions,
             object_rot=np.broadcast_to(np.eye(3), (frames, 3, 3)),
             gripper_pos=positions, gripper_opening=np.zeros(frames),
             left_contact=grasp, right_contact=grasp, target_contact=grasp, success=grasp)
    row = dict(episode_id="goal2-scene-0012-attempt-0", group_id="goal2-scene-0012",
               split="validation", frames_total=frames, ends=[15, 25, 35, 45, 55],
               row_start=9, row_stop=14, video_sha256="a" * 64)
    receipt = dict(row, fps=20, observables_sha256=digest(telemetry))
    receipt_file = tmp_path / "receipt.json"
    receipt_file.write_text(json.dumps(receipt))
    plan = {row["episode_id"]: dict(row, video_path=str(video))}
    labels = {key: np.array([value]) for key, value in
              dict(episode=0, current=9, future=13, end=15, scene=12, train=False).items()}
    physical, grasped, hashes = read_states(plan, [row], labels)
    np.testing.assert_allclose(physical[:, 0, 0], [0.15, 0.55])
    np.testing.assert_array_equal(grasped[:, 0], [False, True])
    assert hashes == {row["episode_id"]: receipt["observables_sha256"]}
    with pytest.raises(ValueError, match="inconsistent matched frame"):
        read_states(plan, [row], dict(labels, future=np.array([12])))
    with pytest.raises(ValueError, match="invalid pair indices"):
        read_states(plan, [row], dict(labels, future=np.array([14])))
    receipt_file.write_text(json.dumps(dict(receipt, observables_sha256="b" * 64)))
    with pytest.raises(ValueError, match="telemetry digest mismatch"):
        read_states(plan, [row], labels)


def test_frozen_linear_probes_and_train_class_coverage():
    x = torch.tensor([[-1., 1.], [0., 1.], [1., 1.], [2., 1.]], device="cpu", dtype=torch.float64)
    y = torch.cat((2 * x[:, :1], x[:, 1:]), dim=1)
    grasp = x[:, 0] > 0
    fitted = fit_probes(x, y, grasp)
    prediction, decisions = probe(fitted, x)
    np.testing.assert_allclose(prediction, y.numpy(), atol=0.03)
    np.testing.assert_array_equal(decisions >= 0, grasp.numpy())
    future, _ = probe(fitted, x + 2)
    assert future[0, 0] > prediction[0, 0]
    with pytest.raises(ValueError, match="requires both classes"):
        fit_probes(x, y, torch.ones_like(grasp))


def test_metrics_and_bootstrap_window_multiplicities():
    first = np.r_[0., 0., 0., 0., 0., 0., 0., np.eye(3).ravel()]
    second = np.r_[.03, .04, 0., 0., .02, 0., .001, np.diag([-1., -1., 1.]).ravel()]
    offsets = errors(np.stack((first, first)), np.stack((first, second)))
    np.testing.assert_allclose(offsets, [[0, 0, 0, 0], [5, 180, 2, 1]], atol=1e-10)
    metrics = summary(offsets, np.array([True, False]), np.array([1., 1.]),
                      np.array([[1, 1], [2, 1], [0, 2]]))
    np.testing.assert_allclose(metrics[0], [2.5, 90, 1, .5, .5])
    np.testing.assert_allclose(metrics[1], [5/3, 60, 2/3, 1/3, .5])
    assert np.isnan(metrics[2, -1])
