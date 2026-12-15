import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cv_final_project.bottle_scale_followups import ARMS, CONDITIONS, SEEDS, fit_condition, profiles, verify_membership
from cv_final_project.bottle_scale_followups_summary import summarize


def _labels(scenes):
    return {
        "train": np.asarray([i % 2 == 0 for i in range(len(scenes))]),
        "scene": np.asarray(scenes),
        "episode": np.arange(len(scenes)),
        "current": np.arange(len(scenes)) * 10,
        "future": np.arange(len(scenes)) * 10 + 4,
        "end": np.full(len(scenes), 15),
        "target": np.arange(len(scenes)) % 3,
    }


def _index(*episodes):
    return {"episodes": [{"episode_id": name} for name in episodes]}


def test_legacy_membership_replays_by_episode_and_end():
    old_labels = _labels([1, 2])
    expanded = _labels([1, 2, 100, 101])
    np.testing.assert_array_equal(verify_membership(
        _index("a", "b", "c", "d"), expanded, _index("a", "b"), old_labels, expected=((1, 1), (2, 2)),
    ), [True, True, False, False])
    expanded["end"][0] += 10
    with pytest.raises(ValueError, match="legacy matched labels disagree"):
        verify_membership(_index("a", "b", "c", "d"), expanded,
                          _index("a", "b"), old_labels, expected=((1, 1), (2, 2)))


def _membership():
    return {
        "row": np.arange(6), "scene": np.repeat([2, 102], 3), "episode_id": np.repeat(["old", "new"], 3),
        "end": np.tile([15, 25, 35], 2), "future_end": np.tile([55, 65, 75], 2),
        "target": np.tile([0, 1, 2], 2), "legacy": np.repeat([True, False], 3),
    }


@pytest.mark.parametrize("condition", CONDITIONS)
def test_fixed_fit_keeps_curves_probabilities_and_matching_capacity(condition, tmp_path):
    device = torch.device("cpu")
    generator = torch.Generator(device=device).manual_seed(2026)
    x = torch.randn((12, 1024), generator=generator, device=device)
    membership = _membership()
    raw = {
        "x": x, "future": x.roll(1, dims=1), "grid": None,
        "y": torch.as_tensor(np.tile([0, 1, 2], 4), device=device),
        "train": torch.tensor([True] * 6 + [False] * 6, device=device),
    }
    plan = profiles(condition, seed=2026)
    assert plan["predictor"]["cfg"]["depth"] == (3 if condition == "large" else 1)
    assert plan["predictor"]["cfg"]["width"] == (192 if condition == "large" else 128)
    assert plan["duplicate"] == plan["forecast"]
    for profile in plan.values():
        profile["cfg"]["width"] = 4
        profile["epoch"] = 1
    logs = []
    findings = fit_condition(raw, {"condition": condition, "profiles": plan}, membership, tmp_path, logs.append)
    with np.load(tmp_path / "validation.npz", allow_pickle=False) as saved:
        for key, values in membership.items():
            np.testing.assert_array_equal(saved[key], values)
        for name in ARMS[condition]:
            np.testing.assert_allclose(saved[name].sum(1), 1, atol=1e-6)
            assert findings[name]["epoch"] == 1
            assert findings[name]["optimizer_updates"] == 1
    assert len(logs) == 4


def test_summary_replays_shared_membership_and_paired_scores(tmp_path):
    membership = _membership()
    perfect = np.eye(3)[membership["target"]]
    for condition in CONDITIONS:
        for seed in SEEDS:
            path = tmp_path / f"{condition}-seed{seed}"
            path.mkdir()
            (path / "config.json").write_text(json.dumps({
                "condition": condition, "seed": seed, "qualify": False, "git": "fixture", "gpu": None,
                "training_scenes": [1], "input_hashes": {"index": "fixture"},
            }))
            np.savez(path / "validation.npz", **membership, **dict.fromkeys(ARMS[condition], perfect))
            (path / "results.json").write_text(json.dumps({
                arm: {"validation": {"macro_f1": 1.0}} for arm in ARMS[condition]
            }))
    summary = summarize(tmp_path)
    assert summary["cohorts"]["all"]["windows"] == 6
    assert summary["cohorts"]["added"]["windows"] == 3
    assert summary["paired_macro_f1"]["H3_change_in_forecast_gain"]["ci95"] == [0, 0]


def test_verified_loader_rebuilds_released_labels_and_shares_validation(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from cv_final_project import bottle_scale_followups as study
    from cv_final_project.bottle_stream_labels import build_labels
    from tests.test_bottle_stream_labels import _episode, _indexes

    episodes = [
        _episode(scene, native=95, split=split, **state)
        for offset in (0, 100)
        for split_offset, split in ((0, "train"), (1, "validation"))
        for index, state in enumerate(({"placement": (75, "stable_upright")}, {"tip": 65}, {}))
        for scene in (offset + split_offset + 2 * index,)
    ]
    old_events, old_index = _indexes(*episodes[:6])
    new_events, new_index = _indexes(*episodes)
    old = tmp_path / "legacy"
    old.mkdir()
    (old / "index.json").write_text(json.dumps(old_index))
    np.savez(old / "labels.npz", **build_labels(old_events, old_index)[0])
    monkeypatch.setattr(study, "LABELS_SHA256", study.digest(old / "labels.npz"))
    monkeypatch.setattr(study, "POOLED_INDEX_SHA256", study.digest(old / "index.json"))
    monkeypatch.setattr(study, "RELEASE_SCENE_COUNTS", ((3, 3), (6, 6)))
    release = tmp_path / "release"
    pooled = release / "pooled"
    pooled.mkdir(parents=True)
    alignment = release / "alignment"
    alignment.mkdir()
    features = np.zeros((new_index["episodes"][-1]["row_stop"], 1024), dtype=np.float32)
    np.save(pooled / "global.npy", features)
    new_index["representations"] = {
        "global": {"path": "global.npy", "sha256": study.digest(pooled / "global.npy")},
    }
    (pooled / "index.json").write_text(json.dumps(new_index))
    (alignment / "events.json").write_text(json.dumps(new_events))
    np.savez(alignment / "labels-h40.npz", **build_labels(new_events, new_index)[0])
    hashes = {
        "pooled_index_sha256": study.digest(pooled / "index.json"),
        "events_sha256": study.digest(alignment / "events.json"),
        "labels_sha256": study.digest(alignment / "labels-h40.npz"),
    }
    (alignment / "audit.json").write_text(json.dumps({
        **hashes, "plan_sha256": new_index["plan_sha256"],
        "legacy_scene_ids": {"train": [f"goal2-scene-{k:04d}" for k in (0, 2, 4)],
                             "validation": [f"goal2-scene-{k:04d}" for k in (1, 3, 5)]},
    }))
    args = SimpleNamespace(
        release=release, legacy_pooled=old, legacy_pilot=old, condition="legacy",
        index_sha256=hashes["pooled_index_sha256"], events_sha256=hashes["events_sha256"],
        labels_sha256=hashes["labels_sha256"], audit_sha256=study.digest(alignment / "audit.json"),
    )
    train_old, validation_old, coverage, _ = study.load_data(args, torch.device("cpu"))
    args.condition = "expanded"
    train_new, validation_new, _, _ = study.load_data(args, torch.device("cpu"))
    assert train_new["train"].sum() == 2 * train_old["train"].sum()
    for key in study.MEMBERSHIP:
        np.testing.assert_array_equal(validation_old[key], validation_new[key])
    assert coverage["cohort_label_availability"]["train_legacy"]["tip"]["fail"]["available"] > 0
