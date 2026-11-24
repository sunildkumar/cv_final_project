import csv
import hashlib
import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lightning")

from cv_final_project import synthetic_train


def _digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


@pytest.fixture(autouse=True)
def _single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def data(tmp_path):
    source, cache = ({"schema_version": 1, "records": []} for _ in range(2))
    arrays = {}
    for i, split in enumerate(("train", "train", "train", "validation", "validation", "test", "test", "test")):
        identity = {"sample_id": f"{split}/{i}", "trajectory_id": f"t-{i}", "split": split}
        timing = {"observed_clip_ranges": [[0, 63], [9, 72]], "cutoff_frame": 72}
        geometry = {"fps": 9, "width": 80 + i, "height": 55}
        observed = _digest(f"observed-{i}")
        future = _digest(f"future-{i}")
        source["records"].append({
            **identity, **timing, "target_frame": 99, "target_xy": [10.0 + 4 * i, 25.0 - i],
            "observed": {
                **geometry, "sha256": observed, "path": f"{split}/observed/{i}.mkv",
                "frame_offset": 0, "frame_count": 73,
            },
            "future": {
                **geometry, "sha256": future, "path": f"{split}/future/{i}.mkv",
                "frame_offset": 73, "frame_count": 64,
            },
        })
        file = f"sample-{i}.npz"
        cache["records"].append({
            **identity, **timing, "file": file, "observed_sha256": observed, "future_sha256": future,
            "observed_window_sha256": _digest(f"window-{i}"), "latest_clip_sha256": _digest(f"clip-{i}"),
        })
        arrays[tmp_path / file] = {
            "observed_embeddings": np.asarray([[0.2 * i, 0.3, 0.4], [0.2, -0.4, 0.1 * i]], np.float32),
            "future_embeddings": np.asarray([[0.1, -0.3, 0.2 * i]], np.float32),
            "future_mask": np.asarray([True]),
            "future_clip_ranges": np.asarray([[73, 136]]),
            "sample_id": np.asarray(identity["sample_id"]),
            "observed_clip_ranges": np.asarray(timing["observed_clip_ranges"]),
            "cutoff_frame": np.asarray(timing["cutoff_frame"]),
        }
    source_file, cache_file = tmp_path / "source.json", tmp_path / "cache.json"
    source_file.write_text(json.dumps(source))
    cache["source_manifest_sha256"] = hashlib.sha256(source_file.read_bytes()).hexdigest()
    cache_file.write_text(json.dumps(cache))
    train_val = dict(list(arrays.items())[:5])
    test = dict(list(arrays.items())[5:])
    for path, payload in train_val.items():
        np.savez(path, **payload)
    return (source_file, cache_file), train_val, test


def _config(model="future_embedding_gru", epochs=2):
    return synthetic_train.TrainingConfig(
        model, seed=2026, epochs=epochs, learning_rate=0.003, batch_size=2, aux_weight=0.2,
    )


def test_validation_selects_and_test_uses_one_frozen_checkpoint(tmp_path, data):
    manifests, train_val, test = data
    fit_dir = tmp_path / "fit"
    fit = synthetic_train.fit(*manifests, fit_dir, config=_config(), device="cpu")
    assert fit["status"] == "passed", fit
    assert fit["split_counts"] == {"train": 3, "validation": 2, "test": 3}
    assert fit["optimizer_steps"] == 4
    assert fit["selection"] == {"mode": "min", "monitor": synthetic_train.MONITOR}
    plan = json.loads((fit_dir / "plan.json").read_text())
    assert plan["status"] == "planned" and plan["max_steps"] == 4
    assert plan["split_sample_ids"] == fit["split_sample_ids"]
    checkpoint = fit_dir / fit["selected_checkpoint"]
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert fit["selected_checkpoint_sha256"] == digest
    with (fit_dir / fit["metrics_csv"]).open() as handle:
        curve = list(csv.DictReader(handle))
    assert set(curve[0]) >= {"train/aux_mse", "validation/aux_mse"}
    assert not any(k.startswith("test/") for k in curve[0])
    scores = [float(row[synthetic_train.MONITOR]) for row in curve if row[synthetic_train.MONITOR]]
    assert len(scores) == 2
    assert fit["validation_mean_xy_error_px"] == min(scores)
    for key, count in (("train/sample_count", 3), ("train/aux_valid_count", 3),
                       ("validation/sample_count", 2), ("validation/aux_valid_count", 2)):
        assert [float(row[key]) for row in curve if row[key]] == [count, count]

    # Converse of the fit above. Test must work with only its payloads present.
    for path in train_val:
        path.unlink()
    for path, payload in test.items():
        np.savez(path, **payload)
    test_dir = tmp_path / "test"
    fit_report = fit_dir / "report.json"
    evaluated = synthetic_train.evaluate(*manifests, test_dir, fit_report=fit_report, device="cpu")
    assert evaluated["status"] == "passed", evaluated
    assert evaluated["selected_checkpoint_sha256"] == digest
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest
    predictions = json.loads((test_dir / evaluated["predictions"]).read_text())["records"]
    assert [row["sample_id"] for row in predictions] == ["test/5", "test/6", "test/7"]
    errors = []
    for row in predictions:
        error = math.dist(row["target_xy_px"], row["prediction_xy_px"])
        assert row["xy_error_px"] == pytest.approx(error)
        errors.append(error)
    assert evaluated["test_metrics"][synthetic_train.METRIC] == pytest.approx(sum(errors) / len(errors))
    assert evaluated["test_metrics"]["aux_mse"] >= 0
    assert evaluated["test_metrics"]["sample_count"] == evaluated["test_metrics"]["aux_valid_count"] == 3
    assert not any(test_dir.glob("*.ckpt"))

    checkpoint.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checkpoint hash"):
        synthetic_train.evaluate(*manifests, tmp_path / "tampered", fit_report=fit_report, device="cpu")


def test_baseline_logs_pixel_error_without_auxiliary_loss(tmp_path, data):
    manifests, _, _ = data
    fit_dir = tmp_path / "baseline"
    fit = synthetic_train.fit(*manifests, fit_dir, config=_config("current_clip_mlp", 1), device="cpu")
    assert fit["status"] == "passed", fit
    with (fit_dir / fit["metrics_csv"]).open() as handle:
        curve = list(csv.DictReader(handle))
    assert set(curve[0]) >= {"train/mean_xy_error_px", "validation/mean_xy_error_px"}
    assert not any(k.endswith("/aux_mse") for k in curve[0])

    cache = manifests[1]
    cache.write_text(cache.read_text() + "\n")
    with pytest.raises(ValueError, match="cache_manifest_sha256 differs"):
        synthetic_train.evaluate(
            *manifests, tmp_path / "changed-cache", fit_report=fit_dir / "report.json", device="cpu",
        )


def test_explicit_offline_tracking_writes_named_run(tmp_path, data, monkeypatch):
    pytest.importorskip("wandb")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    manifests, _, _ = data
    output = tmp_path / "offline"
    report = synthetic_train.fit(
        *manifests, output, config=_config("current_clip_mlp", 1), device="cpu",
        tracking="offline", wandb_project="synthetic-forecasting-test",
    )
    assert report["status"] == "passed", report
    assert report["wandb"]["name"].startswith("train-current-clip-mlp-synthetic-acceleration-baseline-seed2026-")
    assert list(output.glob("wandb/offline-run-*/run-*.wandb"))


@pytest.mark.parametrize("all_masked", [False, True])
def test_auxiliary_epoch_uses_valid_target_denominator(all_masked):
    class ZeroForecast(torch.nn.Module):
        def forward(self, observed):
            return observed.new_zeros((len(observed), 2)), observed.new_zeros((len(observed), 1, 2))

    data = []
    for index, factor in enumerate((2.0, None, 4.0, 6.0, None)):
        valid = factor is not None and not all_masked
        value = factor if valid else float("nan")
        data.append({
            "observed_embeddings": torch.zeros(1, 2, device="cpu"),
            "target_xy": torch.zeros(2, device="cpu"),
            "future_embeddings": torch.full((1, 2), value, device="cpu"),
            "future_mask": torch.tensor([valid], device="cpu"),
            "metadata": {
                "width": 80, "height": 80, "cutoff_frame": 72, "target_frame": 99,
                "sample_id": str(index), "trajectory_id": str(index), "split": "test",
            },
        })
    runner = synthetic_train.SyntheticForecastModule(
        ZeroForecast(), use_future=True, learning_rate=0.001, aux_weight=0.1,
    )
    trainer = synthetic_train.pl.Trainer(
        accelerator="cpu", devices=1, logger=False, enable_checkpointing=False,
        enable_progress_bar=False, enable_model_summary=False,
    )
    loader = torch.utils.data.DataLoader(data, batch_size=2, num_workers=0)
    (result,) = trainer.test(runner, dataloaders=loader, verbose=False)
    assert result["test/sample_count"] == 5
    assert result["test/aux_valid_count"] == (0 if all_masked else 3)
    assert result["test/aux_mse"] == pytest.approx(0.0 if all_masked else (4.0 + 16.0 + 36.0) / 3)
    assert result["test/loss"] == pytest.approx(0.0 if all_masked else (2 * 0.4 + 2 * 2.6) / 5)
