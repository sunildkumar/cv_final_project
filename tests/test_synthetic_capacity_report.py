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


def _copy_fit(root, model, variant, size, count):
    directory = root / model / "deep" / "fit"
    fit = json.loads((directory / "report.json").read_bytes())
    out = root / model / variant / "fit"
    fit["config"].update(size)
    fit["model_settings"] = capacity._model_settings(model, **size)
    fit["parameter_count"] = count
    _write(out / "report.json", fit)
    (out / "metrics.csv").write_bytes((directory / "metrics.csv").read_bytes())
    ckpt = out / fit["selected_checkpoint"]
    ckpt.parent.mkdir()
    ckpt.write_bytes((directory / fit["selected_checkpoint"]).read_bytes())


def test_joint_selects_prespecified_fits_and_compares_pinned_prior(tmp_path, comparison):
    plan, root, source = comparison
    prior = capacity.select(plan, capacity._digest(plan), tmp_path / "prior")
    prior_sha = capacity._digest(prior)
    joint = capacity._approved_variants(joint_only=True)
    for model, sizes in joint.items():
        _copy_fit(root, model, "joint", sizes["joint"], 400)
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


def test_scaled2x_compares_across_both_archives(tmp_path, comparison):
    plan, root, source = comparison
    prior_path = capacity.select(plan, capacity._digest(plan), tmp_path / "prior")
    prior = json.loads(prior_path.read_bytes())
    joint_rows = []
    for model, (width, depth, count) in capacity._SCALED2X_REFERENCE_SIZES.items():
        deep = next(row for row in prior["candidates"] if row["model"] == model and row["variant"] == "deep")
        if width == 128:
            deep.update(parameter_count=count, validation_mean_xy_error_px=1.)
            joint_rows.append({**deep, "variant": "joint", "width": 256, "validation_mean_xy_error_px": 5.})
        else:
            joint_rows.append({**deep, "variant": "joint", "width": width, "depth": depth,
                               "parameter_count": count, "validation_mean_xy_error_px": 1.})
    prior["winners"] = [min((row for row in prior["candidates"] if row["model"] == model),
                            key=lambda row: row["validation_mean_xy_error_px"]) for model in capacity._MODELS]
    _write(prior_path, prior)
    joint_selection = _write(tmp_path / "joint.json", {
        **prior, "selection_scope": "joint-only", "candidates": joint_rows, "winners": joint_rows,
    })
    variants = capacity._approved_variants(scaled2x=True)
    for model, settings in variants.items():
        _copy_fit(root, model, "scaled2x", settings["scaled2x"], capacity._SCALED2X_SETTINGS[model][2])
    plan = _write(tmp_path / "scaled-plan.json", {
        **json.loads(plan.read_bytes()), "variants": variants, "scale_ratio_min": 1.9, "scale_ratio_max": 2.1,
        "scale_references": {model: dict(zip(capacity._CAPACITY_KEYS, values, strict=True))
                             for model, values in capacity._SCALED2X_REFERENCE_SIZES.items()},
        "prior_selection_sha256": capacity._digest(prior_path),
        "joint_selection_sha256": capacity._digest(joint_selection),
    })
    out = tmp_path / "scaled"
    capacity.main([
        "select-scaled2x", "--plan", str(plan), "--expected-plan-sha256", capacity._digest(plan),
        "--output-dir", str(out), "--prior-selection", str(prior_path), "--joint-selection", str(joint_selection),
        "--expected-prior-selection-sha256", capacity._digest(prior_path),
        "--expected-joint-selection-sha256", capacity._digest(joint_selection),
    ])
    selected = out / "selection.json"
    binding = json.loads(selected.read_bytes())
    assert binding["selection_scope"] == "scaled2x-only"
    assert binding["candidates"] == binding["winners"]
    assert [row["variant"] for row in binding["scaled2x_references"]["best"].values()] == [
        "deep", "joint", "joint", "deep",
    ]
    assert "Parameter ratio" in (out / "validation.md").read_text()

    test_root, final = tmp_path / "scaled-test", tmp_path / "scaled-summary.md"
    _write_test_reports(test_root, root, binding["winners"])
    capacity.report(selected, capacity._digest(selected), root, test_root, source, final)
    assert final.read_text().count("| scaled2x | 5.0000 |") == 4


def _duration_fit(root, model, variant, curve, *, stopping=None, max_epochs=120):
    settings = capacity._approved_variants(scaled2x=stopping is None, long2x=stopping is not None)
    _copy_fit(root, model, variant, settings[model][variant], capacity._SCALED2X_SETTINGS[model][2])
    directory = root / model / variant / "fit"
    report_path = directory / "report.json"
    fit = json.loads(report_path.read_bytes())
    epochs = len(curve) if stopping is None else max_epochs
    fit["config"]["epochs"] = epochs
    fit.update(max_steps=epochs, optimizer_steps=len(curve), validation_mean_xy_error_px=min(val for _, val in curve))
    if stopping is not None:
        fit["config"]["stop_on_overfit"] = True
        fit.update(stopping=stopping, overfit_stopping_rule=capacity._OVERFIT)
    _write(report_path, fit)
    rows = []
    for epoch, (training, validation) in enumerate(curve):
        row = {"epoch": epoch}
        for split, score in (("train", training), ("validation", validation)):
            count = capacity._COUNTS[split]
            metrics = dict(loss=.5, xy_mse=.5, mean_xy_error_px=score, sample_count=count)
            if model == capacity._JOINT:
                metrics.update(aux_mse=.4, aux_valid_count=count)
            row.update({f"{split}/{key}": value for key, value in metrics.items()})
        rows.append(row)
    with (directory / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return report_path


def test_long2x_replays_both_stopping_paths_and_audits_archive(tmp_path, comparison, monkeypatch):
    base_plan, root, source = comparison
    base = json.loads(base_plan.read_bytes())
    monkeypatch.setitem(capacity._BUDGET, "epochs", 60)
    ids = capacity._source_inventory(json.loads(source.read_bytes()))
    archive_plan = {**base, "epochs": 60, "variants": capacity._approved_variants(scaled2x=True)}
    archived = []
    for model in capacity._MODELS:
        _duration_fit(root, model, "scaled2x", [(10., 10.)] * 60)
        row, _ = capacity._fit(root, model, "scaled2x", archive_plan, ids)
        archived.append(row)
    archive = _write(tmp_path / "balanced-selection.json", {
        **archive_plan, "status": "passed", "selection_scope": "scaled2x-only",
        "candidates": archived, "winners": archived,
    })
    early = {"reason": "overfit", "epoch": 50, "stopped_early": True, "consecutive_confirming_blocks": 3,
             "reference_block": dict(first_epoch=1, last_epoch=5, training_mean_xy_error_px=10.,
                                     validation_mean_xy_error_px=10.),
             "latest_block": dict(first_epoch=46, last_epoch=50, training_mean_xy_error_px=8.,
                                  validation_mean_xy_error_px=12.)}
    full = {"reason": "epoch_budget", "epoch": 120, "stopped_early": False}
    for index, model in enumerate(capacity._MODELS):
        curve = [(10., 10.)] * 35 + [(8., 12.)] * 15 if index == 0 else [(10., 120 - e) for e in range(120)]
        _duration_fit(root, model, "long2x", curve, stopping=early if index == 0 else full)
    plan = _write(tmp_path / "long-plan.json", {
        **base, "epochs": 120, "stop_on_overfit": True, "variants": capacity._approved_variants(long2x=True),
        "scaled_selection_sha256": capacity._digest(archive), "scaled_fit_root": str(root),
    })
    out = tmp_path / "long"
    capacity.main([
        "select-long2x", "--plan", str(plan), "--expected-plan-sha256", capacity._digest(plan), "--output-dir", str(out),
        "--scaled-selection", str(archive), "--expected-scaled-selection-sha256", capacity._digest(archive),
    ])
    selected = out / "selection.json"
    binding = json.loads(selected.read_bytes())
    assert binding["selection_scope"] == "long2x-only"
    assert binding["candidates"] == binding["winners"]
    models = binding["long2x_comparison"]["models"]
    assert models["current_clip_mlp"]["prefix_epochs"] == 50
    assert models["current_clip_mlp"]["archived_prefix_replay"]["max_absolute_validation_difference_px"] == 2.
    assert models["causal_gru"]["prefix_best"]["epoch"] == 60
    assert models["causal_gru"]["full_best"]["epoch"] == 120

    test_root, final = tmp_path / "long-test", tmp_path / "long-summary.md"
    _write_test_reports(test_root, root, binding["winners"])
    capacity.report(selected, capacity._digest(selected), root, test_root, source, final)
    assert "50/60" in final.read_text()
    assert final.read_text().count("| long2x | 5.0000 |") == 4

    report_path = root / "current_clip_mlp/long2x/fit/report.json"
    original = report_path.read_bytes()
    invalid = json.loads(original)
    invalid["stopping"]["latest_block"]["validation_mean_xy_error_px"] = 99.
    _write(report_path, invalid)
    with pytest.raises(ValueError, match="stopping latest_block"):
        capacity.select(plan, capacity._digest(plan), tmp_path / "invalid", long2x=True,
                        scaled_selection=archive, scaled_selection_sha=capacity._digest(archive))
    report_path.write_bytes(original)

    archived_root = tmp_path / "archived-120"
    for index, model in enumerate(capacity._MODELS):
        (archived_root / model).mkdir(parents=True)
        (root / model / "long2x").rename(archived_root / model / "long2x")
        if index == 0:
            _duration_fit(root, model, "long2x", [(10., 10.)] * 35 + [(8., 12.)] * 15,
                          stopping=early, max_epochs=240)
        else:
            declining = [(10., 120 - epoch / 2) for epoch in range(240)]
            _duration_fit(root, model, "long2x", declining, max_epochs=240,
                          stopping={"reason": "epoch_budget", "epoch": 240, "stopped_early": False})
    plan_240 = _write(tmp_path / "long-plan-240.json", {
        **json.loads(plan.read_bytes()), "epochs": 240, "scaled_fit_root": str(archived_root),
        "scaled_selection_sha256": capacity._digest(selected),
    })
    selection_240 = capacity.select(plan_240, capacity._digest(plan_240), tmp_path / "long-240", long2x=True,
                                    scaled_selection=selected, scaled_selection_sha=capacity._digest(selected))
    binding_240 = json.loads(selection_240.read_bytes())
    comparison_240 = binding_240["long2x_comparison"]
    assert comparison_240["max_epochs"] == 240
    assert comparison_240["comparison_epochs"] == 120
    early_comparison = comparison_240["models"]["current_clip_mlp"]
    assert early_comparison["archived_best"]["completed_epochs"] == 50
    assert early_comparison["archived_prefix_replay"] == {"compared_epochs": 50,
                                                         "max_absolute_train_difference_px": 0.,
                                                         "max_absolute_validation_difference_px": 0.}
    gru_comparison = comparison_240["models"]["causal_gru"]
    assert gru_comparison["prefix_best"]["epoch"] == 120
    assert gru_comparison["full_best"]["epoch"] == 240
    assert gru_comparison["archived_prefix_replay"]["max_absolute_validation_difference_px"] == 59.5
    test_240, final_240 = tmp_path / "long-test-240", tmp_path / "long-summary-240.md"
    _write_test_reports(test_240, root, binding_240["winners"])
    capacity.report(selection_240, capacity._digest(selection_240), root, test_240, source, final_240)
    assert "50/120" in final_240.read_text()
