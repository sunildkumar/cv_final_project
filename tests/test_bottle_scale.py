import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from cv_final_project.bottle_diagnostics import frozen_scores
from cv_final_project.bottle_scale_data import NEW_TRAIN, FRESH_TEST, _registered_scenes, check_matched
from cv_final_project.bottle_scale_score import check_release, oracle_probabilities, probabilities
from cv_final_project.video.bottle_oracle_cache import _sha256, group_splits


def registers():
    groups = group_splits(f"goal2-scene-{i:04d}" for i in range(200))
    return {split: sorted(group for group, role in groups.items() if role == split)
            for split in ("train", "validation", "test")}


def test_original_test_scenes_cannot_replace_registered_train_scenes():
    old = registers()
    original = {split: old[split].copy() for split in ("train", "validation")}
    _registered_scenes(original, "development")
    train = original["train"] + sorted(NEW_TRAIN)
    _registered_scenes(dict(original, train=train), "development")
    train[0] = old["test"][0]
    with pytest.raises(ValueError, match="nested original"):
        _registered_scenes(dict(original, train=train), "development")
    with pytest.raises(ValueError, match="150 new"):
        _registered_scenes({"test": sorted(FRESH_TEST)[:-1] + old["test"][:1]}, "test")


def test_same_scene_membership_still_rejects_duplicate_clips():
    original = registers()
    development = {k: original[k] for k in ("train", "validation")}
    identity = {"parts": [{"plan": "original"}], "encoder": "vjepa", "encoder_revision": "0"}
    episode = SimpleNamespace(row={"clip_sha256": ["same"]})
    small = SimpleNamespace(scene_ids=development, identity=identity)
    large = SimpleNamespace(
        scene_ids=dict(development, train=development["train"] + sorted(NEW_TRAIN)),
        identity=dict(identity, parts=identity["parts"] + [{"plan": "new"}]),
        episodes=[episode],
    )
    with pytest.raises(ValueError, match="exact decoded clip repeats"):
        check_matched(small, large, SimpleNamespace(identity=identity, episodes=[episode]))


def test_cvae_probability_axis_and_literal_single_forecast_replay():
    rng = np.random.default_rng(2030)
    current = rng.normal(size=(3, 4))
    prior_samples = rng.normal(size=(3, 2, 4))
    state = {"mean": rng.normal(size=8), "scale": rng.uniform(.2, 3, size=8),
             "weights": rng.normal(size=9)}
    logits, _, _ = frozen_scores(current, prior_samples.transpose(1, 0, 2), state, "oracle")
    expected = probabilities(logits).T
    np.testing.assert_allclose(oracle_probabilities(current, prior_samples, state), expected)
    np.testing.assert_allclose(oracle_probabilities(current, prior_samples[:, 0], state), expected[:, 0])
    with pytest.raises(ValueError, match="expected current"):
        oracle_probabilities(current, prior_samples.transpose(1, 0, 2), state)


def test_test_release_requires_both_cvae_scales(tmp_path):
    path = tmp_path / "release.json"
    index = {"1x": "a" * 64, "5x": "b" * 64}
    fit = {"1x": "c" * 64, "5x": "d" * 64}
    assessment = "e" * 64
    partial = {"development_index_sha256": index, "deterministic_selection_sha256": fit,
               "assessment_index_sha256": assessment, "cvae_selection_sha256": {"1x": "f" * 64}}
    path.write_text(json.dumps(partial))
    with pytest.raises(ValueError, match="both scales"):
        check_release(path, _sha256(path), index_shas=index, fit_shas=fit, assessment_sha=assessment)
    partial["cvae_selection_sha256"]["5x"] = "0" * 64
    path.write_text(json.dumps(partial))
    assert check_release(path, _sha256(path), index_shas=index, fit_shas=fit, assessment_sha=assessment) == partial
