import json

import numpy as np
import pytest

pytest.importorskip("torch")

from cv_final_project.bottle_spatial_probes import (
    CLASSES,
    PRIMARY_METRIC,
    class_weights,
    feature_stats,
    load_cache,
    project_rotation,
    run_pilot,
    scores,
)


@pytest.fixture
def cache_data():
    random = np.random.default_rng(12)
    n, width = 10, 4
    return {
        "current": random.normal(size=(n, width)).astype(np.float32),
        "bins": random.normal(size=(n, 16, width)).astype(np.float16),
        "split": np.repeat(["train", "validation"], [6, 4]),
        "group_id": np.repeat(["a", "b"], [6, 4]),
        "episode_id": np.repeat(["example_a", "example_b"], [6, 4]),
        "frame": np.r_[np.arange(6), np.arange(4)],
        "object_pos": random.normal(size=(n, 3)).astype(np.float32),
        "gripper_pos": random.normal(size=(n, 3)).astype(np.float32),
        "object_rot": np.broadcast_to(np.eye(3, dtype=np.float32), (n, 3, 3)),
        "gripper_opening": random.random(n).astype(np.float32),
        "grasped": np.arange(n) % 2 == 0,
        "tipped": np.zeros(n, dtype=bool),
        "supported": np.arange(n) == 9,
    }


def test_score_units_and_class_coverage():
    deformed = np.diag([2, 3, -1])
    np.testing.assert_allclose(project_rotation(deformed), np.eye(3))
    truth = {
        "object_pos": np.zeros((2, 3)),
        "gripper_pos": np.zeros((2, 3)),
        "object_rot": np.broadcast_to(np.eye(3), (2, 3, 3)),
        "gripper_opening": np.zeros(2),
    }
    prediction = {
        "object_pos": np.tile([0.03, 0.04, 0], (2, 1)),
        "gripper_pos": np.tile([0.03, 0, 0], (2, 1)),
        "object_rot": np.broadcast_to([[0, -1, 0], [1, 0, 0], [0, 0, 1]], (2, 3, 3)),
        "gripper_opening": np.full(2, 0.002),
    }
    labels = np.asarray([[False, False, False], [True, False, True]])
    metrics = scores(truth, prediction, labels, np.zeros_like(labels), [True, True, False])
    assert metrics == {
        PRIMARY_METRIC: pytest.approx(5),
        "gripper_mean_euclidean_cm": pytest.approx(3),
        "relative_mean_euclidean_cm": pytest.approx(4),
        "gripper_opening_mae_mm": pytest.approx(2),
        "bottle_rotation_mean_geodesic_deg": pytest.approx(90),
        "grasped_balanced_accuracy": pytest.approx(0.5),
        "tipped_balanced_accuracy": None,
        "supported_balanced_accuracy": None,
    }
    np.testing.assert_allclose(
        class_weights(np.asarray([[0, 1], [0, 1], [1, 1], [0, 1]], dtype=bool)),
        [[2 / 3, 0], [2, 1]],
    )


def test_rejects_group_leakage(tmp_path, cache_data):
    cache = tmp_path / "aligned.npz"
    cache_data["group_id"][0] = "b"
    np.savez(cache, **cache_data)
    with pytest.raises(ValueError, match="group_id overlaps"):
        load_cache(cache)


def test_feature_stats_use_train_rows_and_std_floor():
    bins = np.asarray([[[2, 4], [5, 1]],
                       [[4, 4], [5, 5]],
                       [[1000, 1000], [1000, 1000]]], dtype=np.float16)
    mean, scale = feature_stats(bins, np.arange(2))
    np.testing.assert_allclose(mean, [[3, 4], [5, 3]])
    np.testing.assert_allclose(scale, [[1, 1e-6], [1e-6, 2]])


def test_pilot_writes_six_arms_and_aligned_validation_predictions(tmp_path, cache_data):
    cache = tmp_path / "aligned.npz"
    output = tmp_path / "run"
    np.savez(cache, **cache_data)
    run_pilot(cache, output, "a" * 40, wandb_mode="disabled", epochs=2)

    results = json.loads((output / "results.json").read_text())
    assert results["split_counts"]["train"]["rows"] == 6
    assert results["split_counts"]["validation"]["rows"] == 4
    assert results["classification_column_order"] == list(CLASSES)
    assert results["baseline"]["validation"]["grasped_balanced_accuracy"] == 0.5
    assert results["baseline"]["validation"]["supported_balanced_accuracy"] is None
    curves = [json.loads(line) for line in (output / "curves.jsonl").read_text().splitlines()]
    assert len(curves) == 12

    with np.load(output / "validation_predictions.npz", allow_pickle=False) as prediction:
        np.testing.assert_array_equal(prediction["frame"], cache_data["frame"][-4:])
        np.testing.assert_array_equal(prediction["truth_object_pos"], cache_data["object_pos"][-4:])
        assert len(results["arms"]) == 6
        for arm, record in results["arms"].items():
            assert prediction[f"{arm}_class_probability"].shape == (4, 3)
            np.testing.assert_allclose(np.linalg.det(prediction[f"{arm}_object_rot"]), 1)
            assert record["validation"]["supported_balanced_accuracy"] is None
            assert record["validation"] == next(
                row["validation"] for row in curves if row["arm"] == arm and row["epoch"] == 2
            )
