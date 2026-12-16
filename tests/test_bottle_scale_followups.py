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


def _write_fit(root, condition, seed, h2_sha=None):
    from cv_final_project import bottle_scale_followups as study
    membership = _membership()
    perfect = np.eye(3)[membership["target"]]
    tag = f"{condition}-seed{seed}"
    qualification = root / f"{tag}-qualification"
    training = np.arange(100, 106 if condition == "legacy" else 112, dtype=np.int64)
    hashes = {key: "fixture" for key in study.DATA_FILES}
    profile = study.profiles(condition, seed)
    config = {
        "condition": condition, "seed": seed, "git": "fixture", "gpu": "gpu",
        "visible_devices": "GPU-fixture", "training_scenes": [1], "validation_scenes": [2, 102],
        "training_windows": len(training), "training_counts": [len(training)//3] * 3,
        "input_hashes": hashes, "profiles": profile, "horizon_frames": 40,
        "validation_membership_sha256": study.membership_digest(membership),
    }
    if h2_sha:
        config["h2_proof_sha256"] = h2_sha
    for qualifying, path in ((True, qualification), (False, root / tag)):
        path.mkdir()
        np.save(path / "training-rows.npy", training)
        config["training_rows_sha256"] = study.digest(path / "training-rows.npy")
        config["qualify"] = qualifying
        if not qualifying:
            config["qualification_sha256"] = study.digest(qualification / "qualified.json")
        (path / "config.json").write_text(json.dumps(config))
        (path / "coverage.json").write_text("{}")
        np.savez(path / "validation.npz", **membership, **dict.fromkeys(ARMS[condition], perfect))
        validation = {metric: 1.0 for metric in ("macro_f1", "balanced_accuracy", "failure_precision", "failure_recall")}
        validation["loss"] = 0.0
        result = {
            "validation_sha256": study.digest(path / "validation.npz"),
            "training_rows_sha256": config["training_rows_sha256"],
        }
        for arm, spec in profile.items():
            epochs = 1 if qualifying else spec["epoch"]
            history = "".join(json.dumps({"epoch": epoch}) + "\n" for epoch in range(1, epochs + 1))
            (path / f"{arm}.jsonl").write_text(history)
            result[arm] = {
                "epoch": epochs, "optimizer_updates": epochs,
                "metrics": {"epoch": epochs}, "validation": validation,
            }
        (path / ("qualified.json" if qualifying else "results.json")).write_text(json.dumps(result))
        mode = "qualify" if qualifying else "fit"
        receipt = root / "receipts" / f"{tag}-{mode}"
        receipt.mkdir(parents=True)
        fields = {
            "source": "fixture", "uuid": "GPU-fixture", "mode": mode,
            **{f"{key}_sha256": value for key, value in hashes.items()},
        }
        if not qualifying:
            fields["proof"] = config["qualification_sha256"]
        if h2_sha:
            fields["h2_proof_sha256"] = h2_sha
        (receipt / "start").write_text("".join(f"{key}={value}\n" for key, value in fields.items()))
        (receipt / "finish").write_text("exit=0\n")


def test_summary_replays_h2_before_h3_and_rejects_bad_receipt(tmp_path):
    from cv_final_project.bottle_physical import digest
    for condition in CONDITIONS[:2]:
        for seed in SEEDS:
            _write_fit(tmp_path, condition, seed)
    proof = tmp_path / "h2-proof.json"
    h2 = summarize(tmp_path, "fixture", h2=True)
    proof.write_text(json.dumps(h2))
    assert len(h2["runs"]) == 6
    assert all(key.startswith("H2") for key in h2["paired_macro_f1"])
    for seed in SEEDS:
        _write_fit(tmp_path, "large", seed, digest(proof))
    summary = summarize(tmp_path, "fixture")
    assert summary["cohorts"]["all"]["windows"] == 6
    assert summary["cohorts"]["added"]["windows"] == 3
    assert summary["paired_macro_f1"]["H3_change_in_forecast_gain"]["ci95"] == [0, 0]
    (tmp_path / "receipts/legacy-seed2026-fit/finish").write_text("exit=1\n")
    with pytest.raises(ValueError, match="did not exit successfully"):
        summarize(tmp_path, "fixture", h2=True)


def test_replay_rejects_false_archived_loss_and_wrong_membership(tmp_path):
    from cv_final_project.bottle_scale_followups import replay_scores
    _write_fit(tmp_path, "legacy", 2026)
    path = tmp_path / "legacy-seed2026"
    result = json.loads((path / "results.json").read_text())
    config = json.loads((path / "config.json").read_text())
    expected = _membership()
    expected["end"] = expected["end"] + 10
    with pytest.raises(AssertionError):
        replay_scores(path, config, result, expected)
    result["duplicate"]["validation"]["loss"] = .1
    with pytest.raises(AssertionError):
        replay_scores(path, config, result)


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


def test_cuda_initialization_precedes_memory_accounting_without_gpu(monkeypatch):
    import sys

    from cv_final_project import bottle_scale_followups as study

    calls = []

    def stop_before_loading(*_):
        raise RuntimeError("data load sentinel")

    monkeypatch.setattr(sys, "argv", [
        "fit", "legacy", "release", "legacy-pilot", "legacy-pooled", "out", "--seed", "2026",
        "--device", "cuda", "--qualify",
        *[value for flag in study.DATA_FILES for value in (f"--{flag}-sha256", "synthetic")],
    ])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: calls.append(("init", str(device))))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: calls.append(("reset", str(device))))
    monkeypatch.setattr(study, "load_data", stop_before_loading)
    with pytest.raises(RuntimeError, match="data load sentinel"):
        study.main()
    assert calls == [("init", "cuda:0"), ("reset", "cuda:0")]
