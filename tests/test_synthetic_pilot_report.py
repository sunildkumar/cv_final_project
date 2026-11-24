import csv
import hashlib
import json

import pytest

from cv_final_project.synthetic_pilot_report import build_report


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return _hash(path)


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def artifacts(tmp_path):
    names = ("current_clip_mlp", "causal_gru", "future_embedding_gru", "causal_transformer")
    split_ids = {"train": ["a"], "validation": ["b"], "test": ["c", "d"]}
    counts = {"train": 1, "validation": 1, "test": 2}
    rows = [
        {"sample_id": name, "trajectory_id": name, "split": split, "target_xy": [10, 20],
         "cutoff_frame": 72, "target_frame": 99}
        for split, ids in split_ids.items() for name in ids
    ]
    root = tmp_path / "runs"
    source = tmp_path / "source.json"
    cache = tmp_path / "cache.json"
    baseline = tmp_path / "baseline.json"
    source_hash = _write(source, {"schema_version": 1, "records": rows})
    cache_hash = _write(cache, {"schema_version": 1, "source_manifest_sha256": source_hash,
                                "model_id": "fixture", "model_revision": "checkpoint-encoder"})
    hashes = {"source_manifest_sha256": source_hash, "cache_manifest_sha256": cache_hash}
    selection = {"monitor": "validation/mean_xy_error_px", "mode": "min"}
    bindings = []
    for index, model in enumerate(names):
        model_root = root / model
        fit, test = model_root / "fit", model_root / "test"
        fit.mkdir(parents=True)
        checkpoint = fit / "best.ckpt"
        checkpoint.write_bytes(model.encode())
        checkpoint_hash = _hash(checkpoint)
        config = {"model": model, "batch_size": 16, "epochs": 1, "seed": 2026,
                  "learning_rate": 0.001, "aux_weight": 0.1}
        settings = {"hidden_dim": 128} if index != 2 else {"baseline": {"hidden_dim": 128}}
        common = {
            "schema_version": 1, "status": "passed", "config": config,
            "model_settings": settings, "selection": selection, **hashes,
            "environment": {"git_revision": "fixture-commit"}, "split_sample_ids": split_ids,
            "split_counts": counts, "selected_checkpoint": "best.ckpt",
            "selected_checkpoint_sha256": checkpoint_hash,
        }
        metrics = {"epoch": 0}
        for stage in ("train", "validation"):
            for key in ("loss", "xy_mse", "mean_xy_error_px", "sample_count"):
                metrics[f"{stage}/{key}"] = 1
            if index == 2:
                metrics[f"{stage}/aux_mse"] = metrics[f"{stage}/aux_valid_count"] = 1
        with (fit / "metrics.csv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(metrics))
            writer.writeheader()
            writer.writerow(metrics)
        fit_hash = _write(fit / "report.json", {
            **common, "stage": "fit", "optimizer_steps": 1, "max_steps": 1,
            "validation_mean_xy_error_px": 1, "metrics_csv": "metrics.csv",
        })
        mean = [2, 3, 1, 4][index]
        test_metrics = {"sample_count": 2, "loss": 1, "xy_mse": 1, "mean_xy_error_px": mean}
        if index == 2:
            test_metrics.update({"aux_valid_count": 2, "aux_mse": 1})
        _write(test / "report.json", {
            **common, "stage": "test", "fit_report_sha256": fit_hash, "predictions": "predictions.json",
            "test_metrics": test_metrics,
        })
        _write(test / "predictions.json", {
            "schema_version": 1,
            "records": [{**row, "target_xy_px": [10, 20], "prediction_xy_px": [10 + mean, 20],
                         "xy_error_px": mean} for row in rows[-2:]],
        })
        bindings.append({
            "model": model, "fit_report": fit.joinpath("report.json").relative_to(root).as_posix(),
            "fit_report_sha256": fit_hash, "checkpoint": checkpoint.relative_to(root).as_posix(),
            "checkpoint_sha256": checkpoint_hash,
        })
    _write(root / "validation-selections.json", bindings)
    _write(baseline, {
        "schema_version": 1, "source_manifest_sha256": source_hash, "split": "test", "sample_count": 2,
        "horizon_seconds": 3,
        "baselines": {"persistence": {"sample_count": 2, "mean_euclidean_error_pixels": 5},
                      "quadratic_centroid": {"sample_count": 2, "mean_euclidean_error_pixels": 1}},
        "samples": [{**row, "target_xy_pixels": [10, 20],
                     "predicted_xy_pixels": {"persistence": [15, 20], "quadratic_centroid": [11, 20]},
                     "euclidean_error_pixels": {"persistence": 5, "quadratic_centroid": 1}}
                    for row in rows[-2:]],
    })
    return root, source, cache, baseline


def test_report_compares_paired_predictions(artifacts):
    report = build_report(*artifacts, plan_reference="https://example.com/plan")
    assert "| Future embedding GRU (M3) | 1.0000 | 1.0000 | Yes |" in report
    assert "| Last-centroid persistence | — | 5.0000 |" in report
    assert "M3 − M2 was **-2.0000 px**" in report
    assert "[Frozen execution plan and reproduction commands](https://example.com/plan)" in report


@pytest.mark.parametrize("fault,pattern", [
    ("order", "ordered test IDs differ"),
    ("binding", "checkpoint differs from pre-test binding"),
    ("mean", "reported 100"),
])
def test_report_rejects_mismatched_artifacts(artifacts, fault, pattern):
    root = artifacts[0]
    if fault == "order":
        artifact = root / "causal_gru/test/predictions.json"
        content = json.loads(artifact.read_bytes())
        content["records"].reverse()
    elif fault == "binding":
        artifact = root / "validation-selections.json"
        content = json.loads(artifact.read_bytes())
        content[1]["checkpoint_sha256"] = "different"
    else:
        artifact = root / "causal_gru/test/report.json"
        content = json.loads(artifact.read_bytes())
        content["test_metrics"]["mean_xy_error_px"] = 100
    _write(artifact, content)
    with pytest.raises(ValueError, match=pattern):
        build_report(*artifacts)
