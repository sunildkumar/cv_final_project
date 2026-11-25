"""Audit the fixed S5 width/depth comparison and bind its held-out selections."""

import argparse
import json
import math
from pathlib import Path
import re

from .synthetic_pilot_report import (
    _JOINT, _MODELS, _MONITOR, _SPLITS, _artifact, _check_order, _close,
    _digest, _fit_curve, _number, _require, _resolve, _target, _tracking,
)
from .video.encoder import MODEL_ID, MODEL_REVISION


_BUDGET = {
    "seed": 2026, "epochs": 60, "batch_size": 128, "learning_rate": .001,
    "aux_weight": .1, "num_workers": 2,
}
_COUNTS = {"train": 5000, "validation": 2500, "test": 2500}
_VARIANTS = ("original", "wide", "deep")
_SELECTION = {"monitor": _MONITOR, "mode": "min"}


def _approved_variants(joint_only=False):
    variants = {}
    for name in _MODELS:
        depth = 2 if name == "causal_transformer" else 1
        if joint_only:
            variants[name] = {"joint": {"width": 256, "depth": 2 * depth}}
            continue
        variants[name] = {
            "original": {"width": 128, "depth": depth},
            "wide": {"width": 256, "depth": depth},
            "deep": {"width": 128, "depth": 2 * depth},
        }
    return variants


def _model_settings(model, width, depth):
    base = dict(input_dim=1024, hidden_dim=width, num_layers=depth, dropout=0., output_dim=2)
    if model == _JOINT:
        future = dict(num_future_offsets=1, hidden_dim=128, num_layers=1, dropout=0.)
        return {"baseline": base, "future_head": future}
    if model == "causal_transformer":
        base.update(num_heads=4, feedforward_dim=2 * width, max_history=64)
    return base


def _pinned(path, digest):
    _require(_digest(path) == digest, f"artifact SHA-256 differs: {path}")
    return _artifact(path)


def _source_inventory(source):
    rows = source["records"]
    ids = {split: [row["sample_id"] for row in rows if row["split"] == split] for split in _SPLITS}
    _require({split: len(values) for split, values in ids.items()} == _COUNTS,
             "source split counts differ")
    _require(len({row["sample_id"] for row in rows}) == len(rows) == sum(_COUNTS.values()),
             "source sample IDs repeat or source contains an unknown split")
    _require(len({row["trajectory_id"] for row in rows}) == len(rows),
             "source trajectories repeat")
    return ids


def _cache_identity(cache, source, source_sha):
    expected = {
        "source_manifest_sha256": source_sha, "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "embedding_width": 1024, "include_future": True,
    }
    _require(all(cache.get(key) == value for key, value in expected.items())
             and not ({"partial_benchmark", "partial_cache"} & cache.keys()),
             "cache is not the complete pinned frozen V-JEPA cache")
    sources = {row["sample_id"]: row for row in source["records"]}
    rows = cache["records"]
    _require(len(rows) == len(sources) and {row["sample_id"] for row in rows} == sources.keys(),
             "cache/source membership differs")
    for row in rows:
        raw = sources[row["sample_id"]]
        fields = ("split", "trajectory_id", "cutoff_frame", "observed_clip_ranges")
        _require(all(row[key] == raw[key] for key in fields)
                 and row["observed_sha256"] == raw["observed"]["sha256"]
                 and row["future_sha256"] == raw["future"]["sha256"],
                 f"cache identity differs for {row['sample_id']}")


def _validate_report(report, stage, config, plan, ids):
    expected = {
        "stage": stage,
        "status": "passed",
        "source_manifest_sha256": plan["source_manifest_sha256"],
        "cache_manifest_sha256": plan["cache_manifest_sha256"],
        "cache_model_id": MODEL_ID,
        "cache_model_revision": MODEL_REVISION,
        "split_sample_ids": ids,
        "split_counts": _COUNTS,
        "selection": _SELECTION,
        "metric": "mean_xy_error_px",
        "config": config,
        "model_settings": _model_settings(config["model"], config["width"], config["depth"]),
    }
    for key, value in expected.items():
        _require(report.get(key) == value, f"{config['model']} {stage} {key} differs")
    _require(report["environment"]["git_revision"] == plan["expected_commit"],
             f"{config['model']} {stage} commit differs")


def _fit(root, model, variant, plan, ids):
    fit_path = _resolve(root, f"{model}/{variant}/fit/report.json")
    directory = fit_path.parent
    settings = plan["variants"][model][variant]
    config = {"model": model, **_BUDGET, **settings}
    fit = _artifact(fit_path)
    _validate_report(fit, "fit", config, plan, ids)
    steps = math.ceil(_COUNTS["train"] / _BUDGET["batch_size"]) * _BUDGET["epochs"]
    _require(fit["optimizer_steps"] == fit["max_steps"] == steps and fit["optimizer"] == "Adam"
             and fit["validation_every_epochs"] == 1, f"{model}/{variant} optimizer budget differs")
    count = fit["parameter_count"]
    _require(type(count) is int and count > 0, f"{model}/{variant} invalid parameter count")
    csv_path = _resolve(directory, fit["metrics_csv"])
    score = _fit_curve(csv_path, _BUDGET["epochs"], _COUNTS, model == _JOINT)
    _close(fit["validation_mean_xy_error_px"], score, f"{model}/{variant} validation minimum")
    ckpt = _resolve(directory, fit["selected_checkpoint"])
    checkpoint_sha = _digest(ckpt)
    _require(checkpoint_sha == fit["selected_checkpoint_sha256"], f"{model}/{variant} checkpoint SHA differs")
    return {
        "model": model, "variant": variant, **settings,
        "parameter_count": count, "optimizer_steps": steps,
        "validation_mean_xy_error_px": score,
        "fit_report": fit_path.relative_to(root).as_posix(), "fit_report_sha256": _digest(fit_path),
        "checkpoint": ckpt.relative_to(root).as_posix(), "checkpoint_sha256": checkpoint_sha,
        "metrics_csv": csv_path.relative_to(root).as_posix(), "metrics_csv_sha256": _digest(csv_path),
    }, fit


def _markdown(selection, fits, tests=None):
    joint_only = selection.get("selection_scope") == "joint-only"
    if joint_only:
        title = "S5 joint width/depth follow-up"
        method = ("Each architecture used a prespecified joint increase in width and depth. "
                  "Each fit's checkpoint minimizes validation mean Euclidean XY error.")
    else:
        title = "S5 width/depth ablation" if tests else "S5 width/depth validation selections"
        method = ("For each architecture, the variant with the lowest validation mean Euclidean XY error "
                  "was selected. Exact ties favor original, then wide, then deep.")
    lines = [
        f"# {title}", "", method,
        f"Each fit used Adam at learning rate {_BUDGET['learning_rate']:g}, "
        f"{_BUDGET['epochs']} epochs, batch size {_BUDGET['batch_size']}, and seed {_BUDGET['seed']}.",
        "",
        f"- Plan SHA-256 `{selection['plan_sha256']}`",
        f"- Source manifest SHA-256 `{selection['source_manifest_sha256']}`",
        f"- Cache manifest SHA-256 `{selection['cache_manifest_sha256']}`",
        "",
        "| Architecture | Variant | Width | Depth | Parameters | Validation error (px) | Selected | Fit |",
        "| --- | --- | ---: | ---: | ---: | ---: | :---: | --- |",
    ]
    winners = {row["model"]: row["variant"] for row in selection["winners"]}
    for row in selection["candidates"]:
        model, variant = row["model"], row["variant"]
        selected = "Yes" if winners[model] == variant else "—"
        lines.append(f"| {_MODELS[model]} | {variant} | {row['width']} | {row['depth']} | "
                     f"{row['parameter_count']:,} | {row['validation_mean_xy_error_px']:.4f} | "
                     f"{selected} | {_tracking(fits.get((model, variant), {}))} |")
    prior = selection.get("prior_validation")
    if prior:
        lines += [
            "", "## Validation comparison with the prior ablation", "",
            f"Prior selection SHA-256 `{prior['selection_sha256']}`", "",
            "| Architecture | Original (px) | Wide (px) | Deep (px) | Joint (px) | Joint minus prior best (px) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in selection["winners"]:
            model = row["model"]
            original, wide, deep = (prior["scores"][model][variant] for variant in _VARIANTS)
            joint = row["validation_mean_xy_error_px"]
            lines.append(f"| {_MODELS[model]} | {original:.4f} | {wide:.4f} | {deep:.4f} | "
                         f"{joint:.4f} | {joint - min(original, wide, deep):+.4f} |")
    if tests:
        lines += [
            "", "## Held-out results", "",
            "| Architecture | Variant | Test error (px) | Test | Checkpoint SHA-256 |",
            "| --- | --- | ---: | --- | --- |",
        ]
        for row in selection["winners"]:
            model, variant = row["model"], row["variant"]
            score, tracking = tests[model]
            lines.append(f"| {_MODELS[model]} | {variant} | {score:.4f} | {tracking} | "
                         f"`{row['checkpoint_sha256']}` |")
    return "\n".join(lines) + "\n"


def _prior_validation(path, sha, plan):
    prior = _pinned(path, sha)
    _require(prior["status"] == "passed" and "selection_scope" not in prior,
             "expected the prior passing 12-fit selection")
    for key in ("source_manifest_sha256", "cache_manifest_sha256"):
        _require(prior[key] == plan[key], f"prior selection {key} differs")
    expected = [(model, variant) for model in _MODELS for variant in _VARIANTS]
    rows = prior["candidates"]
    _require([(row["model"], row["variant"]) for row in rows] == expected,
             "prior candidate matrix differs")
    sizes = _approved_variants()
    scores = {model: {} for model in _MODELS}
    for row in rows:
        model, variant = row["model"], row["variant"]
        _require(all(row[key] == value for key, value in sizes[model][variant].items()),
                 f"prior {model}/{variant} width/depth differs")
        score = _number(row["validation_mean_xy_error_px"])
        _require(score >= 0, f"prior {model}/{variant} validation score is negative")
        scores[model][variant] = score
    winners = [min((row for row in rows if row["model"] == model),
                   key=lambda row: scores[model][row["variant"]]) for model in _MODELS]
    _require(prior["winners"] == winners, "prior validation winners differ")
    return {"selection_sha256": sha, "scores": scores}


def select(plan_path, plan_sha, output, *, fit_root=None, source_path=None, cache_path=None,
           joint_only=False, prior_selection=None, prior_selection_sha=None):
    """Verify all required fits and bind the four permitted held-out checkpoints."""
    plan = _pinned(plan_path, plan_sha)
    _require(all(type(plan.get(key)) is type(value) and plan[key] == value
                 for key, value in _BUDGET.items()), "fit plan budget differs")
    _require(plan["variants"] == _approved_variants(joint_only), "fit plan width/depth matrix differs")
    _require((prior_selection is None) == (prior_selection_sha is None),
             "prior selection and SHA-256 must be supplied together")
    _require(joint_only or prior_selection is None, "prior selection applies to the joint follow-up")
    _require(re.fullmatch(r"[0-9a-f]{40}", plan["expected_commit"]), "invalid expected commit")
    root = Path(fit_root or plan["output_root"]).resolve(strict=True)
    source = _pinned(Path(source_path or plan["source_manifest"]), plan["source_manifest_sha256"])
    cache = _pinned(Path(cache_path or plan["cache_manifest"]), plan["cache_manifest_sha256"])
    ids = _source_inventory(source)
    _cache_identity(cache, source, plan["source_manifest_sha256"])
    candidates, winners, fits = [], [], {}
    variants = ("joint",) if joint_only else _VARIANTS
    for model in _MODELS:
        architecture = []
        for variant in variants:
            row, fit = _fit(root, model, variant, plan, ids)
            architecture.append(row)
            fits[(model, variant)] = fit
        if not joint_only:
            original, wide, deep = architecture
            _require(min(wide["parameter_count"], deep["parameter_count"]) > original["parameter_count"],
                     f"{model} wide and deep variants must increase parameter count")
        candidates.extend(architecture)
        winners.append(min(architecture, key=lambda row: row["validation_mean_xy_error_px"]))
    result = {
        "schema_version": 1, "status": "passed", "plan_sha256": plan_sha,
        **{key: plan[key] for key in ("expected_commit", "source_manifest_sha256", "cache_manifest_sha256")},
        "candidates": candidates, "winners": winners,
    }
    if joint_only:
        result["selection_scope"] = "joint-only"
    if prior_selection is not None:
        result["prior_validation"] = _prior_validation(prior_selection, prior_selection_sha, plan)
    output.mkdir(parents=True, exist_ok=False)
    (output / "validation.md").write_text(_markdown(result, fits), encoding="utf-8")
    selection = output / "selection.json"
    selection.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return selection


def _test(test_dir, winner, fit, selection, ids, source_rows):
    model = winner["model"]
    test = _artifact(test_dir / "report.json")
    _validate_report(test, "test", fit["config"], selection, ids)
    _require(test["fit_report_sha256"] == winner["fit_report_sha256"]
             and test["selected_checkpoint"] == fit["selected_checkpoint"]
             and test["selected_checkpoint_sha256"] == winner["checkpoint_sha256"]
             and test["parameter_count"] == winner["parameter_count"], f"{model} test selection differs")
    metrics = test["test_metrics"]
    _require(metrics["sample_count"] == _COUNTS["test"], f"{model} test sample count differs")
    required = ["xy_mse", "loss"]
    if model == _JOINT:
        required.append("aux_mse")
        _require(metrics["aux_valid_count"] == _COUNTS["test"], f"{model} test auxiliary coverage differs")
    _require(all(_number(metrics[key]) >= 0 for key in required), f"{model} negative test loss")
    rows = _artifact(_resolve(test_dir, test["predictions"]))["records"]
    _check_order(rows, source_rows, model)
    errors = []
    for row, raw in zip(rows, source_rows, strict=True):
        _require(row["split"] == "test" and row["trajectory_id"] == raw["trajectory_id"],
                 f"{model} test trajectory differs for {raw['sample_id']}")
        target = _target(row, raw, "target_xy_px")
        prediction = row["prediction_xy_px"]
        _require(isinstance(prediction, list) and len(prediction) == 2, "expected 2D test prediction")
        error = math.dist(target, prediction)
        _close(row["xy_error_px"], error, f"{model} row error for {raw['sample_id']}")
        errors.append(error)
    score = math.fsum(errors) / len(errors)
    _close(metrics["mean_xy_error_px"], score, f"{model} test mean")
    return score, _tracking(test)


def report(selection_path, selection_sha, fit_root, test_root, source_path, output):
    """Verify bound fit artifacts and the four post-selection evaluation reports."""
    selection = _pinned(selection_path, selection_sha)
    _require(selection["status"] == "passed", "pretest selection did not pass")
    scope = selection.get("selection_scope")
    _require(scope in (None, "joint-only"), "unknown selection scope")
    joint_only = scope == "joint-only"
    variants = ("joint",) if joint_only else _VARIANTS
    matrix = [(model, variant) for model in _MODELS for variant in variants]
    _require([(row["model"], row["variant"]) for row in selection["candidates"]] == matrix,
             "selection candidate matrix differs")
    _require([row["model"] for row in selection["winners"]] == list(_MODELS), "selection must cover every model")
    source = _pinned(source_path, selection["source_manifest_sha256"])
    ids = _source_inventory(source)
    source_rows = [row for row in source["records"] if row["split"] == "test"]
    fit_root, test_root = fit_root.resolve(strict=True), test_root.resolve(strict=True)
    plan = {**selection, "variants": _approved_variants(joint_only)}
    fits, tests = {}, {}
    for row in selection["candidates"]:
        model, variant = row["model"], row["variant"]
        computed, fit = _fit(fit_root, model, variant, plan, ids)
        _require(row == computed, f"{model}/{variant} differs from pretest results")
        fits[(model, variant)] = fit
    for winner in selection["winners"]:
        model, variant = winner["model"], winner["variant"]
        candidates = [row for row in selection["candidates"] if row["model"] == model]
        _require(winner == min(candidates, key=lambda row: row["validation_mean_xy_error_px"]),
                 f"{model} held-out winner is not the selected validation minimum")
        test_dir = _resolve(test_root, f"{model}/test")
        tests[model] = _test(test_dir, winner, fits[(model, variant)], selection, ids, source_rows)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(_markdown(selection, fits, tests))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    pretest = stages.add_parser("select", help="bind four winners from the 12 fit reports")
    joint = stages.add_parser("select-joint", help="bind the four prespecified joint configurations")
    for stage in (pretest, joint):
        stage.add_argument("--plan", type=Path, required=True)
        stage.add_argument("--expected-plan-sha256", required=True)
        stage.add_argument("--output-dir", type=Path, required=True)
        stage.add_argument("--fit-root", type=Path)
        stage.add_argument("--source-manifest", type=Path)
        stage.add_argument("--cache-manifest", type=Path)
    joint.add_argument("--prior-selection", type=Path)
    joint.add_argument("--expected-prior-selection-sha256")
    final = stages.add_parser("report", help="audit and report the four held-out evaluations")
    final.add_argument("--selection", type=Path, required=True)
    final.add_argument("--expected-selection-sha256", required=True)
    final.add_argument("--fit-root", type=Path, required=True)
    final.add_argument("--test-root", type=Path, required=True)
    final.add_argument("--source-manifest", type=Path, required=True)
    final.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.stage in ("select", "select-joint"):
            selection = select(args.plan, args.expected_plan_sha256, args.output_dir, fit_root=args.fit_root,
                               source_path=args.source_manifest, cache_path=args.cache_manifest,
                               joint_only=args.stage == "select-joint",
                               prior_selection=getattr(args, "prior_selection", None),
                               prior_selection_sha=getattr(args, "expected_prior_selection_sha256", None))
            print(f"{_digest(selection)}  {selection}")
        else:
            report(args.selection, args.expected_selection_sha256, args.fit_root, args.test_root,
                   args.source_manifest, args.output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"S5 capacity report: {error}\n")


if __name__ == "__main__":
    main()
