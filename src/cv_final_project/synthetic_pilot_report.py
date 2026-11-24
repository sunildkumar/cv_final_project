"""Audit S5 artifacts and write the fixed synthetic forecasting comparison."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


_MODELS = {
    "current_clip_mlp": "Current clip MLP (M1)",
    "causal_gru": "Causal GRU (M2)",
    "future_embedding_gru": "Future embedding GRU (M3)",
    "causal_transformer": "Causal transformer (M4)",
}
_JOINT = "future_embedding_gru"
_SPLITS = ("train", "validation", "test")
_MONITOR = "validation/mean_xy_error_px"
_BASELINES = {"persistence": "Last-centroid persistence", "quadratic_centroid": "Quadratic centroid"}


def _require(condition, context):
    if not condition:
        raise ValueError(context)


def _digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _artifact(path):
    data = json.loads(path.read_bytes())
    _require(isinstance(data, dict) and type(data.get("schema_version")) is int
             and data["schema_version"] == 1, f"expected a schema version 1 artifact: {path}")
    return data


def _resolve(directory, value):
    relative = Path(value)
    path = (directory / relative).resolve()
    _require(not relative.is_absolute() and path.is_relative_to(directory) and path != directory,
             f"artifact path escapes {directory}: {value}")
    return path


def _number(value):
    number = float(value)
    _require(math.isfinite(number), f"nonfinite metric: {value!r}")
    return number


def _close(actual, expected, context):
    # A physical XY pair rounds in float32 before publication. Its recomputed
    # Euclidean norm need not round like the runner's normalized-difference norm.
    _require(math.isclose(_number(actual), _number(expected), rel_tol=1e-6, abs_tol=2e-5),
             f"{context}: reported {actual!r}, recomputed {expected!r}")


def _target(row, raw, key):
    xy = row[key]
    _require(isinstance(xy, list) and len(xy) == 2, f"expected two coordinates: {key}")
    for observed, expected in zip(xy, raw["target_xy"], strict=True):
        _close(observed, expected, f"target coordinate for {raw['sample_id']}")
    for frame in ("cutoff_frame", "target_frame"):
        _require(row[frame] == raw[frame], f"{frame} differs from source for {raw['sample_id']}")
    return xy


def _check_order(rows, source_rows, context):
    ids = [row["sample_id"] for row in rows]
    _require(ids == [row["sample_id"] for row in source_rows], f"{context}: ordered test IDs differ")


def _fit_curve(path, epochs, counts, use_future):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    scores = {}
    required = ("loss", "xy_mse", "mean_xy_error_px", "sample_count")
    if use_future:
        required += ("aux_mse", "aux_valid_count")
    for split in ("train", "validation"):
        for metric in required:
            key = f"{split}/{metric}"
            values = {}
            for row in rows:
                if row.get(key) not in (None, ""):
                    epoch = int(row["epoch"])
                    _require(epoch not in values, f"duplicate {key} at epoch {epoch}: {path}")
                    values[epoch] = _number(row[key])
            _require(set(values) == set(range(epochs)), f"missing or extra epochs for {key}: {path}")
            _require(all(value >= 0 for value in values.values()), f"negative {key}: {path}")
            if metric in ("sample_count", "aux_valid_count"):
                _require(all(value == counts[split] for value in values.values()),
                         f"wrong coverage for {key}: {path}")
            if key == _MONITOR:
                scores = values
    _require(not any(key.startswith("test/") for row in rows for key in row if row[key]),
             f"fit curve contains test metrics: {path}")
    return min(scores.values())


def _read_model(root, name, source_hash, cache_hash, split_ids, test_rows):
    fit_dir = (root / name / "fit").resolve()
    test_dir = (root / name / "test").resolve()
    fit_path = fit_dir / "report.json"
    fit, test = _artifact(fit_path), _artifact(test_dir / "report.json")
    counts = {split: len(ids) for split, ids in split_ids.items()}
    selection = {"monitor": _MONITOR, "mode": "min"}
    for report, stage in ((fit, "fit"), (test, "test")):
        _require(report["stage"] == stage and report["status"] == "passed", f"{name} {stage} failed")
        _require(report["config"]["model"] == name, f"{name} {stage} report has the wrong model")
        _require(report["source_manifest_sha256"] == source_hash, f"{name} {stage} source hash differs")
        _require(report["cache_manifest_sha256"] == cache_hash, f"{name} {stage} cache hash differs")
        _require(report["split_sample_ids"] == split_ids and report["split_counts"] == counts,
                 f"{name} {stage} split inventory differs from the source")
        _require(report["selection"] == selection, f"{name} {stage} checkpoint selection differs")
    _require(fit["config"] == test["config"] and fit["model_settings"] == test["model_settings"],
             f"{name} fit/test settings differ")
    _require(test["fit_report_sha256"] == _digest(fit_path), f"{name} test points to a different fit report")
    selected = fit["selected_checkpoint"]
    checksum = _digest(_resolve(fit_dir, selected))
    _require(test["selected_checkpoint"] == selected
             and fit["selected_checkpoint_sha256"] == test["selected_checkpoint_sha256"] == checksum,
             f"{name} selected checkpoint identity differs")
    config = fit["config"]
    expected_steps = math.ceil(counts["train"] / config["batch_size"]) * config["epochs"]
    _require(fit["max_steps"] == fit["optimizer_steps"] == expected_steps, f"{name} optimizer budget differs")
    validation = _fit_curve(_resolve(fit_dir, fit["metrics_csv"]), config["epochs"], counts, name == _JOINT)
    _close(fit["validation_mean_xy_error_px"], validation, f"{name} selected validation minimum")
    metrics = test["test_metrics"]
    _require(metrics["sample_count"] == counts["test"], f"{name} test sample count differs")
    if name == _JOINT:
        _require(metrics["aux_valid_count"] == counts["test"], f"{name} test auxiliary coverage differs")
        _number(metrics["aux_mse"])
    _number(metrics["xy_mse"])
    _number(metrics["loss"])
    rows = _artifact(_resolve(test_dir, test["predictions"]))["records"]
    _check_order(rows, test_rows, name)
    errors = []
    for row, raw in zip(rows, test_rows, strict=True):
        _require(row["split"] == "test" and row["trajectory_id"] == raw["trajectory_id"],
                 f"{name} prediction identity differs for {raw['sample_id']}")
        target = _target(row, raw, "target_xy_px")
        error = math.dist(target, row["prediction_xy_px"])
        _close(row["xy_error_px"], error, f"{name} row error for {raw['sample_id']}")
        errors.append(error)
    mean = math.fsum(errors) / len(errors)
    _close(metrics["mean_xy_error_px"], mean, f"{name} test mean")
    return fit, test, validation, mean, errors


def _read_baselines(path, source_hash, test_rows):
    report = _artifact(path)
    _require(report["source_manifest_sha256"] == source_hash and report["split"] == "test",
             "baseline source or split differs")
    _require(report["horizon_seconds"] == 3 and report["sample_count"] == len(test_rows),
             "baseline horizon or coverage differs")
    rows = report["samples"]
    _check_order(rows, test_rows, "baselines")
    errors = {name: [] for name in _BASELINES}
    for row, raw in zip(rows, test_rows, strict=True):
        target = _target(row, raw, "target_xy_pixels")
        for name, values in errors.items():
            error = math.dist(target, row["predicted_xy_pixels"][name])
            _close(row["euclidean_error_pixels"][name], error, f"{name} row error for {raw['sample_id']}")
            values.append(error)
    means = {name: math.fsum(values) / len(values) for name, values in errors.items()}
    for name, mean in means.items():
        facts = report["baselines"][name]
        _require(facts["sample_count"] == len(test_rows), f"{name} sample count differs")
        _close(facts["mean_euclidean_error_pixels"], mean, f"{name} test mean")
    return means


def _tracking(report):
    run = report.get("wandb")
    if run and run.get("url"):
        return f"[W&B]({run['url']})"
    return "Offline" if report.get("tracking_mode") == "offline" else "—"


def _check_pretest_binding(root, result):
    rows = json.loads((root / "validation-selections.json").read_bytes())
    _require(isinstance(rows, list) and [row["model"] for row in rows] == list(_MODELS),
             "pre-test validation selection binding must cover all four models in order")
    for row in rows:
        fit, test, _, _, _ = result[row["model"]]
        fit_path = Path(row["model"]) / "fit"
        _require(row["fit_report"] == (fit_path / "report.json").as_posix()
                 and row["fit_report_sha256"] == test["fit_report_sha256"],
                 f"{row['model']} fit report differs from pre-test binding")
        _require(row["checkpoint"] == (fit_path / fit["selected_checkpoint"]).as_posix()
                 and row["checkpoint_sha256"] == fit["selected_checkpoint_sha256"],
                 f"{row['model']} checkpoint differs from pre-test binding")


def _paired_bootstrap(aux, gru):
    differences = np.asarray(aux) - np.asarray(gru)
    rng = np.random.default_rng(2026)
    draws = np.asarray([rng.choice(differences, size=len(differences), replace=True).mean()
                        for _ in range(2000)])
    return float(differences.mean()), np.quantile(draws, [0.025, 0.975]).tolist()


def build_report(run_root, source_manifest, cache_manifest, baseline_report, plan_reference=None):
    """Return the Markdown report after checking all required run artifacts."""
    root = Path(run_root).resolve()
    source_path, cache_path = Path(source_manifest), Path(cache_manifest)
    source_hash, cache_hash = _digest(source_path), _digest(cache_path)
    source, cache = _artifact(source_path), _artifact(cache_path)
    _require(cache["source_manifest_sha256"] == source_hash, "cache source manifest hash differs")
    rows = source["records"]
    all_ids = [row["sample_id"] for row in rows]
    _require(len(set(all_ids)) == len(all_ids), "source sample IDs are duplicated")
    _require({row["split"] for row in rows} == set(_SPLITS), "expected exactly train, validation and test")
    split_ids = {split: [row["sample_id"] for row in rows if row["split"] == split] for split in _SPLITS}
    test_rows = [row for row in rows if row["split"] == "test"]
    result = {name: _read_model(root, name, source_hash, cache_hash, split_ids, test_rows)
              for name in _MODELS}
    _check_pretest_binding(root, result)
    means = _read_baselines(Path(baseline_report), source_hash, test_rows)
    baseline = means["persistence"]
    first_fit = result["current_clip_mlp"][0]
    shared = {key: value for key, value in first_fit["config"].items() if key != "model"}
    revision = first_fit["environment"]["git_revision"]
    _require(revision, "fit source revision unavailable")
    for name, (fit, test, _, _, _) in result.items():
        _require({key: value for key, value in fit["config"].items() if key != "model"} == shared,
                 f"{name} training budget or settings differ")
        _require(fit["environment"]["git_revision"] == test["environment"]["git_revision"] == revision,
                 f"{name} source revision differs")
    _require(result[_JOINT][0]["model_settings"]["baseline"] == result["causal_gru"][0]["model_settings"],
             "GRU model settings differ from the auxiliary GRU baseline")
    delta, (lo, hi) = _paired_bootstrap(result[_JOINT][4], result["causal_gru"][4])
    environment = first_fit["environment"]
    lines = [
        "# S5 synthetic acceleration pilot", "", "## Method", "",
        "Predict the center position three seconds after the last observed frame from frozen cached video embeddings.",
        "Select each checkpoint by the minimum validation mean Euclidean XY error. Evaluate the fixed selections once on test.",
        "Both centroid references use observed frames. The learned models use only the frozen embeddings as forward inputs.", "",
        f"- Source revision: `{revision}`.",
        f"- Source manifest SHA-256: `{source_hash}`.",
        f"- Cache manifest SHA-256: `{cache_hash}`.",
        f"- Frozen encoder: `{cache['model_id']}` at `{cache['model_revision']}`.",
        f"- Split counts: {len(split_ids['train']):,} train, {len(split_ids['validation']):,} validation, "
        f"{len(test_rows):,} test trajectories.",
        f"- Seed {shared['seed']}, {shared['epochs']} epochs, batch size {shared['batch_size']}, "
        f"Adam learning rate {shared['learning_rate']:g}, future-MSE weight {shared['aux_weight']:g}.",
        f"- Fit runtime: {environment.get('cuda_device_name', environment.get('device', 'unknown'))}, "
        f"Python {environment.get('python', 'unknown')}, PyTorch {environment.get('torch', 'unknown')}, "
        f"Lightning {environment.get('lightning', 'unknown')}.",
        f"- Run artifacts: `{root}`.",
    ]
    if plan_reference:
        lines.append(f"- [Frozen execution plan and reproduction commands]({plan_reference}).")
    lines.extend([
        "", "## Results", "",
        "| Model | Validation mean XY error (px) | Test mean XY error (px) | Beats persistence | Train / validation | Test |",
        "| --- | ---: | ---: | :---: | :---: | :---: |",
    ])
    for name, label in _MODELS.items():
        fit, test, validation, mean, _ = result[name]
        better = "Yes" if mean < baseline else "No"
        lines.append(f"| {label} | {validation:.4f} | {mean:.4f} | {better} | {_tracking(fit)} | {_tracking(test)} |")
    for name, label in _BASELINES.items():
        better = "—" if name == "persistence" else ("Yes" if means[name] < baseline else "No")
        lines.append(f"| {label} | — | {means[name]:.4f} | {better} | — | — |")
    lines.extend([
        "", f"M3 − M2 was **{delta:+.4f} px** on the paired test set "
        f"(95% percentile bootstrap interval [{lo:+.4f}, {hi:+.4f}] px). "
        "The bootstrap draws 2,000 samples of test trajectories with replacement using NumPy PCG64 seed 2026.",
        "This interval describes the fixed checkpoints on this test set. There was one training seed, "
        "and the study covers controlled synthetic motion.", "",
        "| Model | Validation-selected checkpoint SHA-256 |",
        "| --- | --- |",
    ])
    for name, label in _MODELS.items():
        lines.append(f"| {label} | `{result[name][0]['selected_checkpoint_sha256']}` |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run-root", "source-manifest", "cache-manifest", "baseline-report", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--plan-reference")
    args = parser.parse_args(argv)
    try:
        report = build_report(args.run_root, args.source_manifest, args.cache_manifest,
                              args.baseline_report, args.plan_reference)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(report)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"report audit failed: {exc}\n")


if __name__ == "__main__":
    main()
