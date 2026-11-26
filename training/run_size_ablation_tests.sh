#!/usr/bin/env bash
# Evaluate each frozen width/depth selection once, on its approved floodcity GPU.
set -euo pipefail

fail() { printf 'size ablation test: %s\n' "$*" >&2; exit 1; }
[[ $# == 5 ]] || fail 'usage: training/run_size_ablation_tests.sh PLAN PLAN_SHA256 SELECTION SELECTION_SHA256 TEST_ROOT'
[[ $(hostname -s) == floodcity ]] || fail 'this launch path is restricted to floodcity'
[[ $2 =~ ^[0-9a-f]{64}$ && $4 =~ ^[0-9a-f]{64}$ ]] || fail 'expected exact plan and selection SHA-256 digests'
[[ $(git rev-parse --show-toplevel) == "$PWD" && -f training/uv.lock ]] || fail 'run from the repository root'
[[ -z $(git status --porcelain) ]] || fail 'checkout must be clean'
[[ -n ${UV_PROJECT_ENVIRONMENT:-} && -x $UV_PROJECT_ENVIRONMENT/bin/python ]] || fail 'set UV_PROJECT_ENVIRONMENT to the prepared training venv'
[[ -n ${WANDB_API_KEY:-} ]] || fail 'load the approved online W&B credentials into the environment'
export UV_PROJECT_ENVIRONMENT
UV_PROJECT_ENVIRONMENT=$(realpath -e -- "$UV_PROJECT_ENVIRONMENT")
python=$UV_PROJECT_ENVIRONMENT/bin/python
plan=$(realpath -e -- "$1")
plan_sha=$2
selection=$(realpath -e -- "$3")
selection_sha=$4
output=$(realpath -m -- "$5")
[[ ! -e $output && -d $(dirname -- "$output") ]] || fail 'test root must be fresh and have an existing parent'
head=$(git rev-parse HEAD)
boot_id=$(cat /proc/sys/kernel/random/boot_id)

# Freeze validation selections before reading any test payload, then audit the
# exact cache and winning checkpoints that will be passed to the trainer.
settings=$("$python" - "$plan" "$plan_sha" "$selection" "$selection_sha" "$output" "$head" "$boot_id" <<'PY'
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys

plan_path, plan_sha, selection_path, selection_sha, output, head, boot = sys.argv[1:]
models = ("current_clip_mlp", "causal_gru", "future_embedding_gru", "causal_transformer")
counts = {"train": 5000, "validation": 2500, "test": 2500}


def require(condition, detail):
    if not condition:
        raise SystemExit(f"size ablation evaluation: {detail}")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path, expected):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, f"hash differs for {path}")
    body = json.loads(raw)
    require(type(body.get("schema_version")) is int and body["schema_version"] == 1,
            f"unsupported schema: {path}")
    return body


def resolved(value):
    path = Path(value)
    require(path.is_absolute(), f"expected an absolute path: {path}")
    return path.resolve(strict=True)


def field(value):
    text = str(value)
    require(text and not any(ord(char) < 32 for char in text), "invalid field in reviewed artifact")
    return text


plan = read(Path(plan_path), plan_sha)
selection = read(Path(selection_path), selection_sha)
require(plan["expected_commit"] == head and plan["boot_id"] == boot,
        "checkout or boot differs from reviewed plan")
require(digest(Path("training/uv.lock")) == plan["training_lock_sha256"],
        "training lock differs from reviewed plan")
require(plan.get("tracking", "online") == "online" and plan["wandb_project"] == "synthetic-forecasting",
        "unexpected W&B tracking or project")
timeout = plan["test_timeout_seconds"]
require(type(timeout) is int and timeout > 0, "expected an explicit finite evaluation timeout")
source, cache, producer = map(resolved, (plan["source_manifest"], plan["cache_manifest"], plan["cache_pilot_report"]))
fit_root = resolved(plan["output_root"])
output = Path(output)
require(not any(output.is_relative_to(path) or path.is_relative_to(output) for path in
                (source.parent, cache.parent, producer.parent))
        and not fit_root.is_relative_to(output)
        and not any(output.is_relative_to(fit_root / name) for name in models),
        "test output must be distinct from data, fit, and cache artifact roots")
source_sha, cache_sha = plan["source_manifest_sha256"], plan["cache_manifest_sha256"]
source_doc, cache_doc = read(source, source_sha), read(cache, cache_sha)
producer_doc = read(producer, plan["cache_pilot_report_sha256"])
require(all(producer_doc.get(key) == value for key, value in {
    "mode": "full", "status": "complete", "source_commit": plan["cache_source_commit"],
    "source_manifest_sha256": source_sha, "cache_manifest_sha256": cache_sha, "split_counts": counts,
}.items()), "cache producer does not certify the reviewed full cache")
require(all(cache_doc.get(key) == value for key, value in {
    "source_manifest_sha256": source_sha, "include_future": True, "embedding_width": 1024,
    "model_id": "facebook/vjepa2-vitl-fpc64-256",
    "model_revision": "b3c1679b7c34d3255ef3547f27c7b226aefab26f",
}.items()) and not ({"partial_cache", "partial_benchmark"} & cache_doc.keys()), "unexpected encoder cache")
source_rows, cache_rows = source_doc["records"], cache_doc["records"]
source_ids = {row["sample_id"]: (row["split"], row["trajectory_id"]) for row in source_rows}
cache_ids = {row["sample_id"]: (row["split"], row["trajectory_id"]) for row in cache_rows}
require(len(source_ids) == len(source_rows) == len(cache_ids) == len(cache_rows)
        and source_ids == cache_ids and Counter(split for split, _ in source_ids.values()) == counts,
        "source/cache split membership differs")

require(all(selection.get(key) == value for key, value in {
    "status": "passed", "plan_sha256": plan_sha, "expected_commit": head,
    "source_manifest_sha256": source_sha, "cache_manifest_sha256": cache_sha,
}.items()), "selection differs from the reviewed plan or is incomplete")
winners = selection["winners"]
require([row["model"] for row in winners] == list(models), "expected exactly one winner for each model")
candidates = selection["candidates"]
scope = selection.get("selection_scope")
scopes = {
    None: ("original", "wide", "deep"),
    "joint-only": ("joint",),
    "scaled2x-only": ("scaled2x",),
    "long2x-only": ("long2x",),
}
require(scope in scopes, "unsupported size ablation selection scope")
variant_names = scopes[scope]
if scope is not None:
    require(candidates == winners, "selection must bind the sole fit for each architecture")
require([(row["model"], row["variant"]) for row in candidates]
        == [(model, variant) for model in models for variant in variant_names],
        "selection candidate inventory differs from its reviewed scope")
scaled = scope in ("scaled2x-only", "long2x-only")
long_run = scope == "long2x-only"
if long_run:
    epoch_budget = plan["epochs"]
    require(type(epoch_budget) is int and epoch_budget in (120, 240),
            "long2x requires a reviewed budget of 120 or 240 epochs")
    protocol = {
        "epochs": epoch_budget, "batch_size": 128, "seed": 2026, "learning_rate": 0.001,
        "aux_weight": 0.1, "num_workers": 2, "stop_on_overfit": True,
    }
    stopping_rule = {
        "minimum_confirmation_epoch": 40, "block_epochs": 5, "validation_increase_fraction": 0.10,
        "training_decrease_fraction": 0.02, "consecutive_blocks": 3, "metric": "mean_xy_error_px",
    }
    require(all(type(plan.get(key)) is type(value) and plan[key] == value
                for key, value in protocol.items()), "unexpected long2x training protocol")
    require(plan.get("overfit_stopping_rule", stopping_rule) == stopping_rule,
            "unexpected reviewed overfit stopping rule")
    steps_per_epoch = (counts["train"] + protocol["batch_size"] - 1) // protocol["batch_size"]
if scaled:
    scaled_variant = variant_names[0]
    references = plan["scale_references"]
    ratio_min, ratio_max = plan["scale_ratio_min"], plan["scale_ratio_max"]
    require((ratio_min, ratio_max) == (1.9, 2.1), "invalid reviewed bounds for the scaled parameter ratio")
    require(set(plan["variants"]) == set(references) == set(models),
            "scaled plan must bind one candidate and reference for each architecture")
    # Tuples are width, depth, trainable parameter count for the reference and scaled fit.
    geometries = {
        "current_clip_mlp": ((128, 2, 150018), (208, 3, 302610)),
        "causal_gru": ((256, 2, 1379842), (344, 3, 2838690)),
        "future_embedding_gru": ((256, 2, 1544834), (344, 3, 3014946)),
        "causal_transformer": ((128, 4, 669826), (168, 5, 1321826)),
    }
    for model in models:
        variants, reference = plan["variants"][model], references[model]
        require(set(variants) == {scaled_variant}, f"{model} must have one {scaled_variant} variant")
        capacity = variants[scaled_variant]
        reference_geometry, scaled_geometry = geometries[model]
        reference_values = tuple(reference.get(key) for key in ("width", "depth", "parameter_count"))
        require(
            set(capacity) == {"width", "depth"}
            and all(type(value) is int for value in reference_values) and reference_values == reference_geometry
            and (capacity["width"], capacity["depth"]) == scaled_geometry[:2]
            and all(type(capacity[key]) is int and capacity[key] > reference[key] for key in ("width", "depth")),
            f"{model} reference or scaled geometry differs from review",
        )
else:
    approved_variants = {}
    for model in models:
        depth = 2 if model == "causal_transformer" else 1
        approved_variants[model] = (
            {"joint": {"width": 256, "depth": 2 * depth}} if scope == "joint-only" else {
                "original": {"width": 128, "depth": depth},
                "wide": {"width": 256, "depth": depth},
                "deep": {"width": 128, "depth": 2 * depth},
            }
        )
    require(plan["variants"] == approved_variants, "plan width/depth matrix differs from the selection scope")
assignments = plan["workers"]
require(set(assignments) == set(models), "expected four approved GPU assignments")
workers, uuids = [], set()
for index, winner in enumerate(winners):
    model, variant = winner["model"], winner["variant"]
    require(variant in variant_names and winner in candidates,
            f"{model} winner is missing from the frozen validation candidates")
    assignment = assignments[model]
    uuid = assignment["gpu_uuid"]
    require(type(assignment["gpu_index"]) is int and assignment["gpu_index"] == index
            and re.fullmatch(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", uuid)
            and uuid not in uuids, f"invalid or repeated GPU for {model}")
    uuids.add(uuid)
    fit_dir = fit_root / model / variant / "fit"
    relative_fit = Path(winner["fit_report"])
    relative_checkpoint = Path(winner["checkpoint"])
    require(relative_fit == (fit_dir / "report.json").relative_to(fit_root)
            and not relative_checkpoint.is_absolute() and ".." not in relative_checkpoint.parts,
            f"unexpected selected artifact path for {model}")
    fit = (fit_root / relative_fit).resolve(strict=True)
    checkpoint = (fit_root / relative_checkpoint).resolve(strict=True)
    require(fit == fit_dir / "report.json" and checkpoint.is_relative_to(fit_dir),
            f"selected artifact escapes the fit for {model}")
    report = read(fit, winner["fit_report_sha256"])
    require(all(report.get(key) == value for key, value in {
        "stage": "fit", "status": "passed",
        "selection": {"monitor": "validation/mean_xy_error_px", "mode": "min"},
        "source_manifest_sha256": source_sha, "cache_manifest_sha256": cache_sha,
        "selected_checkpoint_sha256": winner["checkpoint_sha256"],
        "validation_mean_xy_error_px": winner["validation_mean_xy_error_px"],
        "optimizer_steps": winner["optimizer_steps"], "parameter_count": winner["parameter_count"],
    }.items()) and report["config"]["model"] == model,
            f"{model} fit evidence differs from the frozen winner")
    capacity = plan["variants"][model][variant]
    require(all(type(report["config"][key]) is type(winner[key]) is type(capacity[key]) is int
                and report["config"][key] == winner[key] == capacity[key] for key in ("width", "depth")),
            f"{model} width/depth differs from review")
    if scaled:
        count = winner["parameter_count"]
        require(type(report["parameter_count"]) is type(count) is int and count == geometries[model][1][2]
                and ratio_min <= count / references[model]["parameter_count"] <= ratio_max,
                f"{model} parameter count or ratio differs from review")
    if long_run:
        require(all(type(report["config"].get(key)) is type(value) and report["config"][key] == value
                    for key, value in protocol.items()) and report["overfit_stopping_rule"] == stopping_rule,
                f"{model} long2x fit protocol differs from review")
        stop = report["stopping"]
        epoch, stop_reason = stop["epoch"], stop["reason"]
        require(type(epoch) is int and 1 <= epoch <= protocol["epochs"]
                and stop["stopped_early"] is (epoch < protocol["epochs"])
                and type(report["optimizer_steps"]) is int and report["optimizer_steps"] == epoch * steps_per_epoch
                and report["max_steps"] == protocol["epochs"] * steps_per_epoch,
                f"{model} completed epoch, optimizer steps, or epoch budget differ from review")
        if stop_reason == "epoch_budget":
            require(epoch == protocol["epochs"], f"{model} did not reach its reported epoch budget")
        else:
            block_epochs = stopping_rule["block_epochs"]
            confirmations = stopping_rule["consecutive_blocks"]
            earliest = stopping_rule["minimum_confirmation_epoch"] + (confirmations - 1) * block_epochs
            require(stop_reason == "overfit" and earliest <= epoch and epoch % block_epochs == 0
                    and stop["consecutive_confirming_blocks"] == confirmations,
                    f"{model} reported an invalid overfit stopping epoch")
            earlier, latest = stop["reference_block"], stop["latest_block"]
            require(earlier["last_epoch"] % block_epochs == 0
                    and block_epochs <= earlier["last_epoch"] <= epoch - confirmations * block_epochs
                    and earlier["first_epoch"] == earlier["last_epoch"] - block_epochs + 1
                    and latest["last_epoch"] == epoch and latest["first_epoch"] == epoch - block_epochs + 1,
                    f"{model} reported invalid overfit block timing")
            train, val = "training_mean_xy_error_px", "validation_mean_xy_error_px"
            require(all(type(block[key]) in (int, float) and math.isfinite(block[key]) and block[key] >= 0
                        for block in (earlier, latest) for key in (train, val))
                    and latest[train] < earlier[train]
                    and latest[train] <= earlier[train] * (1 - stopping_rule["training_decrease_fraction"])
                    and latest[val] > earlier[val]
                    and latest[val] >= earlier[val] * (1 + stopping_rule["validation_increase_fraction"]),
                    f"{model} reported overfit block fails the reviewed train/validation divergence")
    require((fit_dir / report["selected_checkpoint"]).resolve(strict=True) == checkpoint
            and digest(checkpoint) == winner["checkpoint_sha256"],
            f"{model} checkpoint differs from the frozen winner")
    workers.append((index, uuid, model, variant, fit, winner["fit_report_sha256"],
                    checkpoint, winner["checkpoint_sha256"]))

seen_paths = set()
for row in cache_rows:
    rel = Path(row["file"])
    path = (cache.parent / rel).resolve(strict=True)
    require(not rel.is_absolute() and ".." not in rel.parts and path.is_relative_to(cache.parent)
            and path.is_file() and path not in seen_paths, f"unexpected cache file: {row['sample_id']}")
    seen_paths.add(path)
    if row["split"] == "test":
        require(digest(path) == row["archive_sha256"], f"test payload digest differs: {row['sample_id']}")
for value in (source, source_sha, cache, cache_sha, plan["wandb_project"], timeout):
    print(field(value))
for worker in workers:
    print("\t".join(map(field, worker)))
PY
) || fail 'reviewed test preflight failed'
mapfile -t fields <<<"$settings"
[[ ${#fields[@]} == 10 ]] || fail 'expected metadata and exactly four approved architecture assignments'
source=${fields[0]}
source_sha=${fields[1]}
cache=${fields[2]}
cache_sha=${fields[3]}
project=${fields[4]}
test_timeout=${fields[5]}
gpu_rows=("${fields[@]:6}")
verify_inputs() {
    printf '%s  %s\n' "$plan_sha" "$plan" "$selection_sha" "$selection" \
        "$source_sha" "$source" "$cache_sha" "$cache" | sha256sum --check --status
    [[ $(git rev-parse HEAD) == "$head" && -z $(git status --porcelain) \
        && $(cat /proc/sys/kernel/random/boot_id) == "$boot_id" ]]
}
verify_inputs

# Hold all four existing project locks before starting any test. Locks remain
# held by this process and are inherited by workers for the full evaluation.
for row in "${gpu_rows[@]}"; do
    IFS=$'\t' read -r index uuid _ <<<"$row"
    [[ $uuid =~ ^GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ]] || fail 'expected a physical GPU UUID'
    lock="/run/lock/cv-final-project-${uuid}.lock"
    exec {lock_fd}>>"$lock"
    flock --nonblock "$lock_fd" || fail "GPU reservation is held: $uuid"
    device=$(timeout 5s nvidia-smi -i "$uuid" --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
    IFS=, read -r actual_index actual_uuid memory_used utilization <<<"${device//[[:space:]]/}"
    [[ $actual_index == "$index" && $actual_uuid == "$uuid" ]] || fail "GPU assignment differs from review: $uuid"
    apps=$(timeout 5s nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits)
    if awk -F, -v gpu="$uuid" '{gsub(/^[[:space:]]+|[[:space:]]+$/, "", $1)} $1 == gpu {found=1} END {exit !found}' <<<"$apps"; then
        fail "approved GPU already has compute processes: $uuid"
    fi
    [[ $memory_used =~ ^[0-9]+$ && $utilization =~ ^[0-9]+$ ]] || fail "GPU occupancy unavailable: $uuid"
    (( memory_used <= 64 && utilization == 0 )) || fail "approved GPU has memory use or activity: $uuid"
done

mkdir -- "$output"
cp -- "$plan" "$output/reviewed-plan.json"
cp -- "$selection" "$output/frozen-selection.json"
printf '%s  %s\n' "$plan_sha" "$output/reviewed-plan.json" "$selection_sha" "$output/frozen-selection.json" |
    sha256sum --check --status
runtime=(uv run --project training --locked --offline --no-sync --extra cu128 python)
export CUBLAS_WORKSPACE_CONFIG=:4096:8 WANDB_MODE=online WANDB_ENTITY=cv-final-project

test_winner() {
    local index uuid model variant fit_report fit_sha checkpoint checkpoint_sha
    IFS=$'\t' read -r index uuid model variant fit_report fit_sha checkpoint checkpoint_sha <<<"$1"
    export CUDA_VISIBLE_DEVICES="$uuid"
    mkdir -- "$output/$model"
    exec > "$output/$model/launcher.log" 2>&1
    printf '%s\n' "source_commit=$head" "boot_id=$boot_id" "gpu_uuid=$uuid" "gpu_index=$index" \
        "selection_sha256=$selection_sha" "plan_sha256=$plan_sha" "model=$model" "variant=$variant" \
        "fit_report_sha256=$fit_sha" "checkpoint_sha256=$checkpoint_sha" "started_utc=$(date -u +%FT%TZ)" \
        > "$output/$model/admission.txt"
    verify_inputs
    printf '%s  %s\n' "$fit_sha" "$fit_report" "$checkpoint_sha" "$checkpoint" | sha256sum --check --status
    timeout --kill-after=30s 120s "${runtime[@]}" - <<'PY'
import importlib.metadata as metadata
from pathlib import Path
import cv_final_project
import torch

if (
    torch.__version__ != "2.11.0+cu128" or torch.version.cuda != "12.8"
    or torch.cuda.device_count() != 1 or metadata.version("lightning") != "2.6.6"
    or metadata.version("wandb") != "0.31.2"
    or not Path(cv_final_project.__file__).resolve().is_relative_to(Path.cwd() / "src")
):
    raise SystemExit("prepared runtime differs from reviewed CUDA stack or source")
PY
    timeout --kill-after=30s "${test_timeout}s" "${runtime[@]}" -m cv_final_project.synthetic_train test \
        --source-manifest "$source" --cache-manifest "$cache" --fit-report "$fit_report" \
        --output "$output/$model/test" --device cuda:0 --tracking online --wandb-project "$project" \
        --variant "size-$variant"
    verify_inputs
    printf '%s  %s\n' "$fit_sha" "$fit_report" "$checkpoint_sha" "$checkpoint" | sha256sum --check --status
    date -u +%FT%TZ > "$output/$model/complete.txt"
}

pids=()
for row in "${gpu_rows[@]}"; do
    test_winner "$row" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
(( status == 0 )) || fail "one or more tests failed; see $output model logs"
date -u +%FT%TZ > "$output/complete.txt"
printf 'size ablation test: all four selected checkpoints evaluated at %s\n' "$output"
