import csv
import json

import pytest

from cv_final_project import synthetic_capacity_report as capacity


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def comparison(tmp_path, monkeypatch):
    counts = {"train": 2, "validation": 1, "test": 1}
    budget = {**capacity._BUDGET, "epochs": 2}
    monkeypatch.setattr(capacity, "_COUNTS", counts)
    monkeypatch.setattr(capacity, "_BUDGET", budget)
    ids = {split: [f"{split}-{i}" for i in range(count)] for split, count in counts.items()}
    records = [
        dict(sample_id=sample, trajectory_id=sample, split=split, target_xy=[4., 5.],
             observed={"sha256": "a" * 64}, future={"sha256": "b" * 64},
             cutoff_frame=72, target_frame=99, observed_clip_ranges=[[0, 63], [9, 72]])
        for split, values in ids.items() for sample in values
    ]
    source = _write(tmp_path / "source.json", {"schema_version": 1, "records": records})
    source_sha = capacity._digest(source)
    cache_rows = [
        {key: raw[key] for key in ("sample_id", "split", "trajectory_id", "cutoff_frame", "observed_clip_ranges")}
        | {"observed_sha256": "a" * 64, "future_sha256": "b" * 64}
        for raw in records
    ]
    cache = _write(tmp_path / "cache.json", dict(
        schema_version=1, source_manifest_sha256=source_sha, model_id=capacity.MODEL_ID,
        model_revision=capacity.MODEL_REVISION, embedding_width=1024, include_future=True, records=cache_rows,
    ))
    cache_sha = capacity._digest(cache)
    root = tmp_path / "fits"
    revision = "1" * 40
    variants = capacity._approved_variants()
    plan = _write(tmp_path / "plan.json", dict(
        schema_version=1, expected_commit=revision, variants=variants, output_root=str(root),
        source_manifest=str(source), cache_manifest=str(cache), source_manifest_sha256=source_sha,
        cache_manifest_sha256=cache_sha, **budget,
    ))
    for index, (model, sizes) in enumerate(variants.items()):
        validation = ((4., 3., 3.), (3., 3., 4.), (4., 5., 2.), (5., 4., 3.))[index]
        for position, (variant, size) in enumerate(sizes.items()):
            out = root / model / variant / "fit"
            ckpt = out / "checkpoints/best.ckpt"
            ckpt.parent.mkdir(parents=True)
            ckpt.write_bytes(f"checkpoint {model}/{variant}".encode())
            csv_path = out / "metrics.csv"
            curve = []
            for epoch in range(budget["epochs"]):
                row = {"epoch": epoch}
                for split in ("train", "validation"):
                    stats = dict(loss=.4, xy_mse=.4, mean_xy_error_px=validation[position] + (1 - epoch),
                                 sample_count=counts[split])
                    if model == capacity._JOINT:
                        stats.update(aux_mse=.7, aux_valid_count=counts[split])
                    row.update({f"{split}/{key}": value for key, value in stats.items()})
                curve.append(row)
            with csv_path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(curve[0]))
                writer.writeheader()
                writer.writerows(curve)
            _write(out / "report.json", dict(
                schema_version=1, stage="fit", status="passed", metric="mean_xy_error_px",
                selection=capacity._SELECTION, config={"model": model, **budget, **size},
                model_settings=capacity._model_settings(model, **size),
                source_manifest_sha256=source_sha, cache_manifest_sha256=cache_sha, split_sample_ids=ids,
                split_counts=counts, cache_model_id=capacity.MODEL_ID, cache_model_revision=capacity.MODEL_REVISION,
                environment={"git_revision": revision}, optimizer="Adam", max_steps=2, optimizer_steps=2,
                validation_every_epochs=1, parameter_count=(100, 200, 300)[position],
                validation_mean_xy_error_px=validation[position], metrics_csv="metrics.csv",
                selected_checkpoint="checkpoints/best.ckpt", selected_checkpoint_sha256=capacity._digest(ckpt),
            ))
    return plan, root, source


def _write_test_reports(test_root, root, winners):
    for winner in winners:
        fit = json.loads((root / winner["fit_report"]).read_bytes())
        model = winner["model"]
        out = test_root / model / "test"
        metrics = dict(loss=.4, xy_mse=.4, sample_count=1, mean_xy_error_px=5.)
        if model == capacity._JOINT:
            metrics.update(aux_mse=.9, aux_valid_count=1)
        _write(out / "report.json", {
            **fit, "stage": "test", "fit_report_sha256": winner["fit_report_sha256"],
            "test_metrics": metrics, "predictions": "predictions.json",
        })
        row = dict(sample_id="test-0", trajectory_id="test-0", split="test", cutoff_frame=72,
                   target_frame=99, target_xy_px=[4., 5.], prediction_xy_px=[7., 9.], xy_error_px=5.)
        _write(out / "predictions.json", {"schema_version": 1, "records": [row]})


def test_binds_validation_winners_and_audits_held_out_predictions(tmp_path, comparison):
    plan, root, source = comparison
    pretest = tmp_path / "pretest"
    selected = capacity.select(plan, capacity._digest(plan), pretest)
    data = json.loads(selected.read_bytes())
    assert [winner["variant"] for winner in data["winners"]] == ["wide", "original", "deep", "deep"]
    assert len(data["candidates"]) == 12
    assert "Validation error (px)" in (pretest / "validation.md").read_text()
    test_root = tmp_path / "test"
    _write_test_reports(test_root, root, data["winners"])
    final = tmp_path / "summary.md"
    capacity.report(selected, capacity._digest(selected), root, test_root, source, final)
    assert "## Held-out results" in final.read_text()
    assert final.read_text().count(" 5.0000 |") >= 4

    (root / data["candidates"][0]["metrics_csv"]).write_text("epoch\n")
    with pytest.raises(ValueError, match="missing or extra epochs"):
        capacity.report(selected, capacity._digest(selected), root, test_root, source, tmp_path / "invalid.md")


def test_rejects_checkpoint_mutation_before_publishing_selections(tmp_path, comparison):
    plan, root, _ = comparison
    (root / "causal_transformer/deep/fit/checkpoints/best.ckpt").write_bytes(b"tampered")
    out = tmp_path / "pretest"
    with pytest.raises(ValueError, match="checkpoint SHA differs"):
        capacity.select(plan, capacity._digest(plan), out)
    assert not out.exists()


def test_joint_selects_prespecified_fits_and_compares_pinned_prior(tmp_path, comparison):
    plan, root, source = comparison
    prior = capacity.select(plan, capacity._digest(plan), tmp_path / "prior")
    prior_sha = capacity._digest(prior)
    joint = capacity._approved_variants(joint_only=True)
    for model, sizes in joint.items():
        directory = root / model / "deep" / "fit"
        fit = json.loads((directory / "report.json").read_bytes())
        out = root / model / "joint" / "fit"
        size = sizes["joint"]
        fit["config"].update(size)
        fit["model_settings"] = capacity._model_settings(model, **size)
        fit["parameter_count"] = 400
        _write(out / "report.json", fit)
        (out / "metrics.csv").write_bytes((directory / "metrics.csv").read_bytes())
        ckpt = out / fit["selected_checkpoint"]
        ckpt.parent.mkdir()
        ckpt.write_bytes((directory / fit["selected_checkpoint"]).read_bytes())
    plan = _write(tmp_path / "joint-plan.json", {**json.loads(plan.read_bytes()), "variants": joint})
    out = tmp_path / "joint-selection"
    capacity.main([
        "select-joint", "--plan", str(plan), "--expected-plan-sha256", capacity._digest(plan),
        "--output-dir", str(out), "--prior-selection", str(prior), "--expected-prior-selection-sha256", prior_sha,
    ])
    selection = out / "selection.json"
    binding = json.loads(selection.read_bytes())
    assert binding["selection_scope"] == "joint-only"
    assert binding["candidates"] == binding["winners"]
    assert [row["depth"] for row in binding["winners"]] == [2, 2, 2, 4]
    assert set(row["width"] for row in binding["winners"]) == {256}
    assert binding["prior_validation"]["selection_sha256"] == prior_sha
    assert "Joint minus prior best (px)" in (out / "validation.md").read_text()
    test_root, final = tmp_path / "joint-test", tmp_path / "joint-summary.md"
    _write_test_reports(test_root, root, binding["winners"])
    capacity.report(selection, capacity._digest(selection), root, test_root, source, final)
    assert final.read_text().count("| joint | 5.0000 |") == 4

    with pytest.raises(ValueError, match="artifact SHA-256 differs"):
        capacity.select(plan, capacity._digest(plan), tmp_path / "bad", joint_only=True,
                        prior_selection=prior, prior_selection_sha="f" * 64)
