"""Audit the fixed S5 width/depth comparison and bind its held-out selections."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean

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
_SCOPED_VARIANTS = {
    None: _VARIANTS, "joint-only": ("joint",), "scaled2x-only": ("scaled2x",), "long2x-only": ("long2x",),
}
_SELECTION = {"monitor": _MONITOR, "mode": "min"}
_LONG_EPOCHS = 120
_LONG_CEILINGS = (_LONG_EPOCHS, 240)
_OVERFIT = {
    "minimum_confirmation_epoch": 40, "block_epochs": 5,
    "validation_increase_fraction": 0.10, "training_decrease_fraction": 0.02,
    "consecutive_blocks": 3, "metric": "mean_xy_error_px",
}
_SCALED2X_SETTINGS = {
    "current_clip_mlp": (208, 3, 302610),
    "causal_gru": (344, 3, 2838690),
    "future_embedding_gru": (344, 3, 3014946),
    "causal_transformer": (168, 5, 1321826),
}
_SCALED2X_REFERENCE_SIZES = {
    "current_clip_mlp": (128, 2, 150018),
    "causal_gru": (256, 2, 1379842),
    "future_embedding_gru": (256, 2, 1544834),
    "causal_transformer": (128, 4, 669826),
}
_CAPACITY_KEYS = ("width", "depth", "parameter_count")
_SCALE_RATIO_MIN, _SCALE_RATIO_MAX = 1.9, 2.1


def _approved_variants(joint_only=False, *, scaled2x=False, long2x=False):
    if scaled2x or long2x:
        variant = "long2x" if long2x else "scaled2x"
        return {name: {variant: {"width": width, "depth": depth}}
                for name, (width, depth, _) in _SCALED2X_SETTINGS.items()}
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


def _error_curve(path, epochs):
    keys = ("train/mean_xy_error_px", _MONITOR)
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    train, validation = ({int(row["epoch"]): _number(row[key]) for row in rows if row.get(key)} for key in keys)
    return [(train[epoch], validation[epoch]) for epoch in range(epochs)]


def _long_ceiling(value):
    _require(type(value) is int and value in _LONG_CEILINGS, "long2x ceiling must be 120 or 240 epochs")
    return value


def _stop_summary(curve, max_epochs):
    block_size = _OVERFIT["block_epochs"]
    reference, consecutive = None, 0
    for epoch in range(block_size, len(curve) + 1, block_size):
        training, validation = map(mean, zip(*curve[epoch - block_size:epoch], strict=True))
        block = {
            "first_epoch": epoch - block_size + 1, "last_epoch": epoch,
            "training_mean_xy_error_px": training, "validation_mean_xy_error_px": validation,
        }
        if reference is None or validation < reference["validation_mean_xy_error_px"]:
            reference, consecutive = block, 0
            continue
        best_train = reference["training_mean_xy_error_px"]
        best_val = reference["validation_mean_xy_error_px"]
        confirms = (epoch >= _OVERFIT["minimum_confirmation_epoch"]
                    and validation > best_val and validation >= best_val * (1 + _OVERFIT["validation_increase_fraction"])
                    and training < best_train and training <= best_train * (1 - _OVERFIT["training_decrease_fraction"]))
        consecutive = consecutive + 1 if confirms else 0
        if consecutive == _OVERFIT["consecutive_blocks"]:
            return {"reason": "overfit", "epoch": epoch, "stopped_early": epoch < max_epochs,
                    "reference_block": reference, "latest_block": block,
                    "consecutive_confirming_blocks": consecutive}
    return {"reason": "epoch_budget", "epoch": max_epochs, "stopped_early": False}


def _validate_stop(fit, curve, model, max_epochs):
    reported, replayed = fit["stopping"], _stop_summary(curve, max_epochs)
    _require(replayed["epoch"] == len(curve) and reported.keys() == replayed.keys(),
             f"{model} stopping evidence differs from the curve")
    for key, value in replayed.items():
        if key in ("reference_block", "latest_block"):
            _require(reported[key].keys() == value.keys(), f"{model} {key} fields differ")
            for field, expected in value.items():
                if field.endswith("_px"):
                    _close(reported[key][field], expected, f"{model} stopping {key} {field}")
                else:
                    _require(reported[key][field] == expected, f"{model} stopping {key} {field} differs")
        else:
            _require(type(reported[key]) is type(value) and reported[key] == value,
                     f"{model} stopping {key} differs")


def _fit(root, model, variant, plan, ids):
    fit_path = _resolve(root, f"{model}/{variant}/fit/report.json")
    directory = fit_path.parent
    settings = plan["variants"][model][variant]
    config = {"model": model, **_BUDGET, **settings}
    long = variant == "long2x"
    if long:
        config.update(epochs=_long_ceiling(plan["epochs"]), stop_on_overfit=True)
    fit = _artifact(fit_path)
    _validate_report(fit, "fit", config, plan, ids)
    epochs = config["epochs"]
    epochs_completed = fit["stopping"]["epoch"] if long else epochs
    if long:
        _require(fit["overfit_stopping_rule"] == _OVERFIT, f"{model} stopping rule differs")
        minimum = _OVERFIT["minimum_confirmation_epoch"] + (_OVERFIT["consecutive_blocks"] - 1) * _OVERFIT["block_epochs"]
        _require(type(epochs_completed) is int and minimum <= epochs_completed <= epochs,
                 f"{model} completed epoch count differs from the approved limits")
    updates = math.ceil(_COUNTS["train"] / config["batch_size"])
    steps = updates * epochs_completed
    _require(fit["optimizer_steps"] == steps and fit["max_steps"] == updates * epochs and fit["optimizer"] == "Adam"
             and fit["validation_every_epochs"] == 1, f"{model}/{variant} optimizer budget differs")
    count = fit["parameter_count"]
    _require(type(count) is int and count > 0, f"{model}/{variant} invalid parameter count")
    if variant in ("scaled2x", "long2x"):
        _require(count == _SCALED2X_SETTINGS[model][2], f"{model}/{variant} parameter count differs")
    csv_path = _resolve(directory, fit["metrics_csv"])
    score = _fit_curve(csv_path, epochs_completed, _COUNTS, model == _JOINT)
    if long:
        _validate_stop(fit, _error_curve(csv_path, epochs_completed), model, epochs)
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
    scope = selection.get("selection_scope")
    duration_comparison = selection.get("long2x_comparison", {})
    max_epochs = duration_comparison.get("max_epochs", _LONG_EPOCHS)
    if scope == "long2x-only":
        title = "S5 training-duration follow-up"
        method = ("The balanced 2× configurations were refit from the same seed. "
                  f"Training ran for up to {max_epochs} epochs, with earlier stopping after sustained train/validation divergence. "
                  "Each fit's checkpoint minimizes validation mean Euclidean XY error.")
    elif scope == "scaled2x-only":
        title = "S5 approximately doubled parameter follow-up"
        method = ("Each architecture used a prespecified wider and deeper configuration targeting twice "
                  "the trainable parameters of its best earlier validation configuration. "
                  "Each fit's checkpoint minimizes validation mean Euclidean XY error.")
    elif scope == "joint-only":
        title = "S5 joint width/depth follow-up"
        method = ("Each architecture used a prespecified joint increase in width and depth. "
                  "Each fit's checkpoint minimizes validation mean Euclidean XY error.")
    else:
        title = "S5 width/depth ablation" if tests else "S5 width/depth validation selections"
        method = ("For each architecture, the variant with the lowest validation mean Euclidean XY error "
                  "was selected. Exact ties favor original, then wide, then deep.")
    duration = f"up to {max_epochs}" if scope == "long2x-only" else str(_BUDGET["epochs"])
    lines = [
        f"# {title}", "", method,
        f"Each fit used Adam at learning rate {_BUDGET['learning_rate']:g}, "
        f"{duration} epochs, batch size {_BUDGET['batch_size']}, and seed {_BUDGET['seed']}.",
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
    references = selection.get("scaled2x_references")
    if references:
        lines += [
            "", "## Comparison with the prior validation best", "",
            f"Prior ablation selection SHA-256 `{references['prior_selection_sha256']}`",
            f"Joint selection SHA-256 `{references['joint_selection_sha256']}`", "",
            "| Architecture | Prior variant | Prior parameters | Parameter ratio | Prior validation (px) | Scaled minus prior (px) |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for row in selection["winners"]:
            model = row["model"]
            baseline = references["best"][model]
            prior_score = baseline["validation_mean_xy_error_px"]
            ratio = row["parameter_count"] / baseline["parameter_count"]
            delta = row["validation_mean_xy_error_px"] - prior_score
            lines.append(f"| {_MODELS[model]} | {baseline['variant']} | {baseline['parameter_count']:,} | "
                         f"{ratio:.3f}× | {prior_score:.4f} | {delta:+.4f} |")
    if duration_comparison:
        comparison_epochs = duration_comparison.get("comparison_epochs", _BUDGET["epochs"])
        lines += [
            "", "## Validation comparison by training duration", "",
            f"Archived selection SHA-256 `{duration_comparison['scaled_selection_sha256']}`", "",
            f"| Architecture | Epochs completed | Stop | Prefix coverage | Prefix best (px) | Full run best (px) | Full minus prefix (px) | Archived coverage | Archived best (px) | Full minus archived (px) |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for model, comparison in duration_comparison["models"].items():
            prefix = comparison["prefix_best"]
            full = comparison["full_best"]
            archived = comparison["archived_best"]["validation_mean_xy_error_px"]
            archive_completed = comparison["archived_best"].get("completed_epochs", comparison_epochs)
            lines.append(f"| {_MODELS[model]} | {comparison['completed_epochs']} | {comparison['stop_reason']} | "
                         f"{comparison['prefix_epochs']}/{comparison_epochs} | {prefix['validation_mean_xy_error_px']:.4f} (epoch {prefix['epoch']}) | "
                         f"{full['validation_mean_xy_error_px']:.4f} (epoch {full['epoch']}) | "
                         f"{full['validation_mean_xy_error_px'] - prefix['validation_mean_xy_error_px']:+.4f} | "
                         f"{archive_completed}/{comparison_epochs} | {archived:.4f} | "
                         f"{full['validation_mean_xy_error_px'] - archived:+.4f} |")
        if duration_comparison["archive_curves_audited"]:
            lines += [
                "", "| Architecture | Compared epochs | Max absolute train difference (px) | Max absolute validation difference (px) |",
                "| --- | ---: | ---: | ---: |",
            ]
            for model, comparison in duration_comparison["models"].items():
                replay = comparison["archived_prefix_replay"]
                lines.append(f"| {_MODELS[model]} | {replay.get('compared_epochs', comparison['prefix_epochs'])} | "
                             f"{replay['max_absolute_train_difference_px']:.6g} | "
                             f"{replay['max_absolute_validation_difference_px']:.6g} |")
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


def _prior_candidates(path, sha, plan, scope):
    prior = _pinned(path, sha)
    _require(prior["status"] == "passed" and prior.get("selection_scope") == scope,
             "prior selection scope or status differs")
    for key in ("source_manifest_sha256", "cache_manifest_sha256"):
        _require(prior[key] == plan[key], f"prior selection {key} differs")
    expected = [(model, variant) for model in _MODELS for variant in _SCOPED_VARIANTS[scope]]
    rows = prior["candidates"]
    _require([(row["model"], row["variant"]) for row in rows] == expected,
             "prior candidate matrix differs")
    sizes = _approved_variants(joint_only=scope == "joint-only", scaled2x=scope == "scaled2x-only",
                               long2x=scope == "long2x-only")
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
    return rows, scores


def _prior_validation(path, sha, plan):
    _, scores = _prior_candidates(path, sha, plan, None)
    return {"selection_sha256": sha, "scores": scores}


def _scaled2x_references(prior_selection, prior_sha, joint_selection, joint_sha, plan, winners):
    prior, _ = _prior_candidates(prior_selection, prior_sha, plan, None)
    joint, _ = _prior_candidates(joint_selection, joint_sha, plan, "joint-only")
    best = {}
    for row in winners:
        model = row["model"]
        baseline = min((item for item in prior + joint if item["model"] == model),
                       key=lambda item: _number(item["validation_mean_xy_error_px"]))
        _require(tuple(baseline[key] for key in _CAPACITY_KEYS) == _SCALED2X_REFERENCE_SIZES[model],
                 f"{model} archived validation best has unexpected width, depth or parameter count")
        ratio = row["parameter_count"] / baseline["parameter_count"]
        _require(_SCALE_RATIO_MIN <= ratio <= _SCALE_RATIO_MAX,
                 f"{model} scaled fit parameter ratio differs from the approved range")
        _require(row["width"] > baseline["width"] and row["depth"] > baseline["depth"],
                 f"{model} scaled fit must increase width and depth from the best prior fit")
        best[model] = {key: baseline[key] for key in ("variant", *_CAPACITY_KEYS, "validation_mean_xy_error_px")}
    return {"prior_selection_sha256": prior_sha, "joint_selection_sha256": joint_sha, "best": best}


def _best_epoch(curve):
    epoch, (_, error) = min(enumerate(curve, start=1), key=lambda item: item[1][1])
    return {"epoch": epoch, "validation_mean_xy_error_px": error}


def _long2x_comparison(archive, archive_sha, archive_root, plan, ids, root, winners, fits):
    max_epochs = _long_ceiling(plan["epochs"])
    long_archive = max_epochs > _LONG_EPOCHS
    comparison_epochs = _LONG_EPOCHS if long_archive else _BUDGET["epochs"]
    archive_scope, archive_variant = ("long2x-only", "long2x") if long_archive else ("scaled2x-only", "scaled2x")
    _require(not long_archive or archive_root is not None, "240-epoch comparison requires the archived fit root")
    prior, _ = _prior_candidates(archive, archive_sha, plan, archive_scope)
    archive_data = _pinned(archive, archive_sha)
    if long_archive:
        _require(archive_data["long2x_comparison"].get("max_epochs", _LONG_EPOCHS) == comparison_epochs,
                 "240-epoch comparison requires the archived 120-epoch ceiling")
    archive_plan = {**archive_data, "epochs": comparison_epochs,
                    "variants": _approved_variants(scaled2x=not long_archive, long2x=long_archive)}
    models = {}
    for row, saved in zip(winners, prior, strict=True):
        model = row["model"]
        _require(all(row[key] == saved[key] for key in _CAPACITY_KEYS), f"{model} archived capacity differs")
        report = fits[(model, "long2x")]
        completed = report["stopping"]["epoch"]
        curve = _error_curve(_resolve(root, row["metrics_csv"]), completed)
        prefix = curve[:comparison_epochs]
        summary = {
            "completed_epochs": completed, "stop_reason": report["stopping"]["reason"],
            "prefix_epochs": len(prefix), "prefix_best": _best_epoch(prefix), "full_best": _best_epoch(curve),
            "archived_best": {key: saved[key] for key in ("validation_mean_xy_error_px", "fit_report_sha256",
                                                         "checkpoint_sha256", "metrics_csv_sha256")},
        }
        if archive_root is not None:
            audited, archived_fit = _fit(archive_root, model, archive_variant, archive_plan, ids)
            _require(audited == saved, f"{model} archived fit differs from its binding")
            archive_completed = archived_fit["stopping"]["epoch"] if long_archive else comparison_epochs
            archive_curve = _error_curve(_resolve(archive_root, saved["metrics_csv"]), archive_completed)
            summary["archived_best"].update(_best_epoch(archive_curve))
            summary["archived_best"]["completed_epochs"] = archive_completed
            overlap = min(len(prefix), archive_completed)
            differences = [(abs(train - old_train), abs(val - old_val))
                           for (train, val), (old_train, old_val) in zip(prefix[:overlap], archive_curve[:overlap], strict=True)]
            train, validation = map(max, zip(*differences, strict=True))
            summary["archived_prefix_replay"] = {"compared_epochs": overlap, "max_absolute_train_difference_px": train,
                                                 "max_absolute_validation_difference_px": validation}
        models[model] = summary
    return {"scaled_selection_sha256": archive_sha, "max_epochs": max_epochs, "comparison_epochs": comparison_epochs,
            "archive_curves_audited": archive_root is not None,
            "models": models}


def select(plan_path, plan_sha, output, *, fit_root=None, source_path=None, cache_path=None,
           joint_only=False, scaled2x=False, long2x=False, prior_selection=None, prior_selection_sha=None,
           joint_selection=None, joint_selection_sha=None, scaled_selection=None, scaled_selection_sha=None,
           scaled_fit_root=None):
    """Verify all required fits and bind the four permitted held-out checkpoints."""
    plan = _pinned(plan_path, plan_sha)
    budget = {**_BUDGET, "epochs": _long_ceiling(plan["epochs"]), "stop_on_overfit": True} if long2x else _BUDGET
    _require(all(type(plan.get(key)) is type(value) and plan[key] == value
                 for key, value in budget.items()), "fit plan budget differs")
    _require(sum((joint_only, scaled2x, long2x)) <= 1, "select one follow-up scope")
    scope = next((name for name, active in (("joint-only", joint_only), ("scaled2x-only", scaled2x),
                                           ("long2x-only", long2x)) if active), None)
    _require(plan["variants"] == _approved_variants(joint_only, scaled2x=scaled2x, long2x=long2x),
             "fit plan width/depth matrix differs")
    _require((prior_selection is None) == (prior_selection_sha is None),
             "prior selection and SHA-256 must be supplied together")
    _require(joint_only or scaled2x or prior_selection is None, "prior selection applies to a joint or scaled follow-up")
    _require((joint_selection is None) == (joint_selection_sha is None),
             "joint selection and SHA-256 must be supplied together")
    _require(scaled2x == (joint_selection is not None) and (not scaled2x or prior_selection is not None),
             "scaled2x requires pinned prior and joint selections")
    _require((scaled_selection is None) == (scaled_selection_sha is None) and long2x == (scaled_selection is not None),
             "long2x requires a pinned comparison selection")
    if long2x:
        _require(plan.get("scaled_selection_sha256", scaled_selection_sha) == scaled_selection_sha,
                 "long2x plan comparison selection SHA-256 differs")
        _require(plan.get("overfit_stopping_rule", _OVERFIT) == _OVERFIT, "long2x plan stopping rule differs")
    if scaled2x:
        expected_references = {model: dict(zip(_CAPACITY_KEYS, values, strict=True))
                               for model, values in _SCALED2X_REFERENCE_SIZES.items()}
        _require(plan["scale_references"] == expected_references, "scaled plan reference capacities differ")
        _require((plan["scale_ratio_min"], plan["scale_ratio_max"]) == (_SCALE_RATIO_MIN, _SCALE_RATIO_MAX),
                 "scaled plan parameter ratio bounds differ")
        for key, sha in (("prior_selection_sha256", prior_selection_sha), ("joint_selection_sha256", joint_selection_sha)):
            _require(plan.get(key, sha) == sha, f"scaled plan {key} differs")
    _require(re.fullmatch(r"[0-9a-f]{40}", plan["expected_commit"]), "invalid expected commit")
    root = Path(fit_root or plan["output_root"]).resolve(strict=True)
    source = _pinned(Path(source_path or plan["source_manifest"]), plan["source_manifest_sha256"])
    cache = _pinned(Path(cache_path or plan["cache_manifest"]), plan["cache_manifest_sha256"])
    ids = _source_inventory(source)
    _cache_identity(cache, source, plan["source_manifest_sha256"])
    candidates, winners, fits = [], [], {}
    variants = _SCOPED_VARIANTS[scope]
    for model in _MODELS:
        architecture = []
        for variant in variants:
            row, fit = _fit(root, model, variant, plan, ids)
            architecture.append(row)
            fits[(model, variant)] = fit
        if scope is None:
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
    if scope:
        result["selection_scope"] = scope
    if scaled2x:
        result["scaled2x_references"] = _scaled2x_references(
            prior_selection, prior_selection_sha, joint_selection, joint_selection_sha, plan, winners,
        )
    elif long2x:
        archive_root = scaled_fit_root or plan.get("scaled_fit_root")
        archive_root = Path(archive_root).resolve(strict=True) if archive_root is not None else None
        result["long2x_comparison"] = _long2x_comparison(
            scaled_selection, scaled_selection_sha, archive_root, plan, ids, root, winners, fits,
        )
    elif prior_selection is not None:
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
    _require(scope in _SCOPED_VARIANTS, "unknown selection scope")
    variants = _SCOPED_VARIANTS[scope]
    matrix = [(model, variant) for model in _MODELS for variant in variants]
    _require([(row["model"], row["variant"]) for row in selection["candidates"]] == matrix,
             "selection candidate matrix differs")
    _require([row["model"] for row in selection["winners"]] == list(_MODELS), "selection must cover every model")
    source = _pinned(source_path, selection["source_manifest_sha256"])
    ids = _source_inventory(source)
    source_rows = [row for row in source["records"] if row["split"] == "test"]
    fit_root, test_root = fit_root.resolve(strict=True), test_root.resolve(strict=True)
    approved = _approved_variants(joint_only=scope == "joint-only", scaled2x=scope == "scaled2x-only",
                                 long2x=scope == "long2x-only")
    plan = {**selection, "variants": approved}
    if scope == "long2x-only":
        plan["epochs"] = _long_ceiling(selection["long2x_comparison"].get("max_epochs", _LONG_EPOCHS))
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
    scaled = stages.add_parser("select-scaled2x", help="bind the four prespecified scaled configurations")
    long = stages.add_parser("select-long2x", help="bind the duration follow-up checkpoints")
    for stage in (pretest, joint, scaled, long):
        stage.add_argument("--plan", type=Path, required=True)
        stage.add_argument("--expected-plan-sha256", required=True)
        stage.add_argument("--output-dir", type=Path, required=True)
        stage.add_argument("--fit-root", type=Path)
        stage.add_argument("--source-manifest", type=Path)
        stage.add_argument("--cache-manifest", type=Path)
    for stage in (joint, scaled):
        stage.add_argument("--prior-selection", type=Path, required=stage is scaled)
        stage.add_argument("--expected-prior-selection-sha256", required=stage is scaled)
    scaled.add_argument("--joint-selection", type=Path, required=True)
    scaled.add_argument("--expected-joint-selection-sha256", required=True)
    long.add_argument("--scaled-selection", type=Path, required=True)
    long.add_argument("--expected-scaled-selection-sha256", required=True)
    long.add_argument("--scaled-fit-root", type=Path)
    final = stages.add_parser("report", help="audit and report the four held-out evaluations")
    final.add_argument("--selection", type=Path, required=True)
    final.add_argument("--expected-selection-sha256", required=True)
    final.add_argument("--fit-root", type=Path, required=True)
    final.add_argument("--test-root", type=Path, required=True)
    final.add_argument("--source-manifest", type=Path, required=True)
    final.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.stage != "report":
            selection = select(args.plan, args.expected_plan_sha256, args.output_dir, fit_root=args.fit_root,
                               source_path=args.source_manifest, cache_path=args.cache_manifest,
                               joint_only=args.stage == "select-joint", scaled2x=args.stage == "select-scaled2x",
                               long2x=args.stage == "select-long2x",
                               prior_selection=getattr(args, "prior_selection", None),
                               prior_selection_sha=getattr(args, "expected_prior_selection_sha256", None),
                               joint_selection=getattr(args, "joint_selection", None),
                               joint_selection_sha=getattr(args, "expected_joint_selection_sha256", None),
                               scaled_selection=getattr(args, "scaled_selection", None),
                               scaled_selection_sha=getattr(args, "expected_scaled_selection_sha256", None),
                               scaled_fit_root=getattr(args, "scaled_fit_root", None))
            print(f"{_digest(selection)}  {selection}")
        else:
            report(args.selection, args.expected_selection_sha256, args.fit_root, args.test_root,
                   args.source_manifest, args.output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"S5 capacity report: {error}\n")


if __name__ == "__main__":
    main()
