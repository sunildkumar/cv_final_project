#!/usr/bin/env bash
# Fit reviewed size variants serially on one architecture's physical GPU.
set +x
set -euo pipefail
umask 077

fail() { printf 'size ablation worker: %s\n' "$*" >&2; exit 1; }
[[ $# == 3 && $2 =~ ^[0-9a-f]{64}$ ]] \
    || fail 'usage: run_size_ablation_worker.sh PLAN.json PLAN_SHA256 ARCH'
architecture=$3
[[ $(hostname -s) == floodcity ]] || fail 'launch path is restricted to floodcity'
[[ $(git rev-parse --show-toplevel) == "$PWD" && -f training/uv.lock ]] || fail 'run from the repository root'
[[ -z $(git status --porcelain) ]] || fail 'checkout must be clean'
[[ -n ${UV_PROJECT_ENVIRONMENT:-} && -x $UV_PROJECT_ENVIRONMENT/bin/python ]] || fail 'set prepared training UV_PROJECT_ENVIRONMENT'
[[ -n ${WANDB_API_KEY:-} ]] || fail 'manager must export the project W&B API key before launch'
wandb_api=https://api.forge.coreweave.com
[[ -z ${WANDB_BASE_URL:-} || $WANDB_BASE_URL == "$wandb_api" || $WANDB_BASE_URL == "$wandb_api/" ]] \
    || fail 'configured W&B API endpoint differs from the reviewed Forge instance'
UV_PROJECT_ENVIRONMENT=$(realpath -e -- "$UV_PROJECT_ENVIRONMENT")
export UV_PROJECT_ENVIRONMENT
python=$UV_PROJECT_ENVIRONMENT/bin/python
plan=$(realpath -e -- "$1")
plan_sha=$2
head=$(git rev-parse HEAD)
boot_id=$(cat /proc/sys/kernel/random/boot_id)

# Authenticate the fixed plan and archive metadata on CPU. Never open a held-out
# NPZ in this worker, and use the exact reviewed bytes for training/validation.
settings=$(CUDA_VISIBLE_DEVICES='' "$python" - "$plan" "$plan_sha" "$head" "$boot_id" "$architecture" <<'PY'
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

plan_path, plan_sha, head, boot, model = sys.argv[1:]
models = ("current_clip_mlp", "causal_gru", "future_embedding_gru", "causal_transformer")
counts = {"train": 5000, "validation": 2500, "test": 2500}
fixed = {"seed": 2026, "batch_size": 128, "learning_rate": 0.001,
         "aux_weight": 0.1, "num_workers": 2, "wandb_project": "synthetic-forecasting"}
revision = "b3c1679b7c34d3255ef3547f27c7b226aefab26f"


def require(condition, message):
    if not condition:
        raise SystemExit(f"size ablation plan: {message}")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def pin(document, key):
    value = document[key]
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), f"invalid {key}")
    return value


def absolute(key):
    path = Path(plan[key])
    require(path.is_absolute(), f"{key} must be absolute")
    return path.resolve(strict=True)


def document(path, expected, label):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, f"{label} differs from review")
    value = json.loads(raw)
    require(isinstance(value, dict) and type(value.get("schema_version")) is int
            and value["schema_version"] == 1, f"unsupported {label} schema")
    return value


plan = document(Path(plan_path), plan_sha, "plan")
require(model in models, "unknown architecture")
require(plan["expected_commit"] == head and plan["boot_id"] == boot, "checkout or boot differs from review")
require(plan["wandb_api_base_url"] == "https://api.forge.coreweave.com", "W&B API endpoint differs from review")
require(pin(plan, "training_lock_sha256") == digest(Path("training/uv.lock")),
        "training lock differs from review")
require(all(type(plan.get(k)) is type(v) and plan[k] == v for k, v in fixed.items()),
        "training settings differ from the fixed size comparison")
require(plan.get("split_counts", counts) == counts, "unexpected reviewed split counts")
require(plan.get("tracking", "online") == "online", "W&B tracking must be online")
assignments = plan["workers"]
require(set(assignments) == set(models), "expected one worker per architecture")
uuids = set()
for index, name in enumerate(models):
    assigned = assignments[name]
    gpu = assigned["gpu_uuid"]
    require(type(assigned["gpu_index"]) is int and assigned["gpu_index"] == index
            and isinstance(gpu, str) and re.fullmatch(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", gpu)
            and gpu not in uuids, f"invalid or repeated GPU for {name}")
    uuids.add(gpu)
index = assignments[model]["gpu_index"]
gpu = assignments[model]["gpu_uuid"]
variants = plan["variants"]
require(isinstance(variants, dict) and set(variants) == set(models)
        and all(isinstance(matrix, dict) for matrix in variants.values()),
        "expected variants for all four architectures")
single_variant = next((name for name in ("joint", "scaled2x", "long2x") if name in variants[model]), None)
variant_names = (single_variant,) if single_variant else ("original", "wide", "deep")
stop_on_overfit = single_variant == "long2x"
epochs = plan.get("epochs")
allowed_epochs = (120, 240) if stop_on_overfit else (60,)
require(type(epochs) is int and epochs in allowed_epochs
        and plan.get("stop_on_overfit", False) is stop_on_overfit,
        "epoch budget or overfit-stop flag differs from the reviewed mode")
scaled = single_variant in ("scaled2x", "long2x")
long_geometry = {
    "current_clip_mlp": (208, 3), "causal_gru": (344, 3),
    "future_embedding_gru": (344, 3), "causal_transformer": (168, 5),
}
references = plan.get("scale_references")
if scaled:
    require(isinstance(references, dict) and set(references) == set(models),
            "expected scale references for all four architectures")
    require((plan.get("scale_ratio_min"), plan.get("scale_ratio_max")) == (1.9, 2.1),
            "scale ratio bounds must be [1.9, 2.1]")
else:
    require(references is None, "scale references are only valid for scaled2x and long2x")


def positive_dimensions(setting, keys):
    return (isinstance(setting, dict) and set(setting) == keys
            and all(type(value) is int and value > 0 for value in setting.values()))


for name, matrix in variants.items():
    require(set(matrix) == set(variant_names)
            and all(positive_dimensions(entry, {"width", "depth"}) for entry in matrix.values()),
            f"unapproved width/depth matrix for {name}")
    if scaled:
        reference = references[name]
        setting = matrix[single_variant]
        require(positive_dimensions(reference, {"width", "depth", "parameter_count"})
                and all(setting[key] > reference[key] for key in ("width", "depth")),
                f"scaled width and depth must both exceed the reference for {name}")
        require(name != "causal_transformer" or setting["width"] % 4 == reference["width"] % 4 == 0,
                "transformer widths must be divisible by four attention heads")
        if stop_on_overfit:
            require((setting["width"], setting["depth"]) == long_geometry[name],
                    f"long2x must keep the balanced geometry for {name}")
        continue
    depth = 2 if name == "causal_transformer" else 1
    geometry = {
        "original": {"width": 128, "depth": depth},
        "wide": {"width": 256, "depth": depth},
        "deep": {"width": 128, "depth": 2 * depth},
        "joint": {"width": 256, "depth": 2 * depth},
    }
    approved = {variant: geometry[variant] for variant in variant_names}
    require(matrix == approved, f"unapproved width/depth matrix for {name}")
budget = plan["fit_timeout_seconds"]
require(type(budget) is int and budget > 0, "fit timeout must be positive integer seconds")

source, cache, evidence = (absolute(key) for key in ("source_manifest", "cache_manifest", "cache_pilot_report"))
source_sha = pin(plan, "source_manifest_sha256")
cache_sha = pin(plan, "cache_manifest_sha256")
evidence_sha = pin(plan, "cache_pilot_report_sha256")
source_doc = document(source, source_sha, "source manifest")
cache_doc = document(cache, cache_sha, "cache manifest")
cache_report = document(evidence, evidence_sha, "cache producer report")
producer = plan["cache_source_commit"]
require(isinstance(producer, str) and re.fullmatch(r"[0-9a-f]{40}", producer), "invalid cache producer commit")
encoder_lock = cache_report.get("runtime_profile", cache_report).get("encoder_lock_sha256")
require(encoder_lock == pin(plan, "cache_encoder_lock_sha256"), "cache encoder lock differs from review")
require(all(cache_report.get(k) == v for k, v in {
    "mode": "full", "status": "complete", "source_commit": producer,
    "source_manifest_sha256": source_sha, "cache_manifest_sha256": cache_sha, "split_counts": counts,
}.items()), "cache producer does not certify the reviewed completed cache")
require(all(cache_doc.get(k) == v for k, v in {
    "source_manifest_sha256": source_sha, "model_id": "facebook/vjepa2-vitl-fpc64-256",
    "model_revision": revision, "embedding_width": 1024, "include_future": True,
}.items()) and not ({"partial_benchmark", "partial_cache"} & cache_doc.keys()),
        "expected the full frozen V-JEPA cache")

source_rows = source_doc["records"]
cache_rows = cache_doc["records"]
source_ids = {row["sample_id"]: (row["split"], row["trajectory_id"]) for row in source_rows}
cache_ids = {row["sample_id"]: (row["split"], row["trajectory_id"]) for row in cache_rows}
require(len(source_ids) == len(source_rows) == len(cache_ids) == len(cache_rows)
        and source_ids == cache_ids and Counter(split for split, _ in source_ids.values()) == counts,
        "source/cache membership differs")
seen_paths = set()
for row in cache_rows:
    rel = Path(row["file"])
    path = (cache.parent / rel).resolve(strict=True)
    require(not rel.is_absolute() and ".." not in rel.parts and path.is_relative_to(cache.parent)
            and path not in seen_paths and path.is_file() and path.stat().st_size > 0,
            f"missing, invalid or repeated cache payload for {row['sample_id']}")
    seen_paths.add(path)
    if row["split"] != "test":
        require(digest(path) == pin(row, "archive_sha256"),
                f"training or validation payload digest differs for {row['sample_id']}")
raw_output = Path(plan["output_root"])
require(raw_output.is_absolute() and not raw_output.is_symlink(),
        "reviewed output_root must be an existing absolute directory")
root = raw_output.resolve(strict=True)
output = root / model
require(root.is_dir() and not output.exists() and not output.is_symlink(),
        "expected a fresh architecture output under the shared root")
require(not any(output.is_relative_to(path.parent) for path in (source, cache, evidence)),
        "output must be outside the source/cache artifacts")
minimum = plan.get("minimum_free_bytes", 1024**3)
require(type(minimum) is int and minimum > 0 and shutil.disk_usage(root).free >= minimum,
        "insufficient free space for the reviewed disk budget")
for value in (source, source_sha, cache, cache_sha, evidence, evidence_sha, output, index, gpu, budget,
              plan["training_lock_sha256"], encoder_lock, producer, epochs, int(stop_on_overfit)):
    line = str(value)
    require(not any(ord(char) < 32 for char in line), "control character in plan field")
    print(line)
for variant in variant_names:
    setting = variants[model][variant]
    reference = (references[model] if scaled
                 else dict.fromkeys(("width", "depth", "parameter_count"), 0))
    print(variant, setting["width"], setting["depth"], reference["width"], reference["depth"],
          reference["parameter_count"])
PY
) || fail 'reviewed plan preflight failed'
mapfile -t fields <<<"$settings"
[[ ${#fields[@]} == 16 || ${#fields[@]} == 18 ]] || fail 'incomplete plan preflight'
source=${fields[0]} source_sha=${fields[1]} cache=${fields[2]} cache_sha=${fields[3]}
evidence=${fields[4]} evidence_sha=${fields[5]} output=${fields[6]} index=${fields[7]}
gpu=${fields[8]} timeout_seconds=${fields[9]} training_lock=${fields[10]}
encoder_lock=${fields[11]} producer=${fields[12]}
epochs=${fields[13]} stop_on_overfit=${fields[14]}
budget_args=(--epochs "$epochs")
if (( stop_on_overfit )); then budget_args+=(--stop-on-overfit); fi

# Keep only this device reserved until all serial attempts have exited.
lock="/run/lock/cv-final-project-${gpu}.lock"
exec 9>>"$lock"
flock --nonblock 9 || fail "GPU reservation is held: $gpu"

probe_idle() {
    local deadline=$((SECONDS + 30)) info actual_index uuid apps
    while (( SECONDS < deadline )); do
        (( ${interrupted:-0} == 0 )) || return "$interrupted"
        info=$(timeout 3s nvidia-smi -i "$gpu" --query-gpu=index,uuid,memory.used,utilization.gpu \
            --format=csv,noheader,nounits) || fail 'GPU identity/occupancy read failed'
        [[ $info != *$'\n'* ]] || fail 'GPU probe returned more than one device'
        IFS=, read -r actual_index uuid memory_used utilization <<<"${info//[[:space:]]/}"
        [[ $actual_index == "$index" && $uuid == "$gpu" ]] || fail 'physical GPU identity differs'
        [[ $memory_used =~ ^[0-9]+$ && $utilization =~ ^[0-9]+$ ]] || fail 'GPU occupancy unavailable'
        apps=$(timeout 3s nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory \
            --format=csv,noheader,nounits) || fail 'GPU process read failed'
        if awk -F, -v gpu="$gpu" '{gsub(/^[[:space:]]+|[[:space:]]+$/, "", $1)} $1 == gpu {found=1} END {exit !found}' <<<"$apps"; then
            fail 'assigned GPU has a compute process; no action taken'
        fi
        if (( memory_used <= 64 && utilization == 0 )); then
            return 0
        fi
        sleep 2
    done
    fail 'assigned GPU did not settle within the telemetry window'
}
probe_idle

mkdir -- "$output"
exec > >(tee "$output/launcher.log") 2>&1
stage=admission
status() {
    printf '{"stage":"%s","state":"%s","exit_code":%s,"updated_utc":"%s"}\n' \
        "$stage" "$1" "$2" "$(date -u +%FT%TZ)" > "$output/status.tmp"
    mv -- "$output/status.tmp" "$output/status.json"
}
end() {
    local result=$?
    trap - EXIT
    if (( result == 0 )); then status complete 0; else status failed "$result"; fi
    exit "$result"
}
trap end EXIT
trap 'interrupted=130' INT
trap 'interrupted=143' TERM
interrupted=0
status running null

cp -- "$plan" "$output/reviewed-plan.json"
printf '%s  %s\n' "$plan_sha" "$output/reviewed-plan.json" | sha256sum --check --status
printf '%s\n' "host=$(hostname)" "boot_id=$boot_id" "source_commit=$head" "architecture=$architecture" \
    "gpu_index=$index" "gpu_uuid=$gpu" "lock=$lock" "launcher_pid=$$" \
    "launcher_start_ticks=$(awk '{print $22}' /proc/$$/stat)" "plan_file_sha256=$plan_sha" \
    "training_lock_sha256=$training_lock" "cache_encoder_lock_sha256=$encoder_lock" "cache_source_commit=$producer" \
    "source_manifest_sha256=$source_sha" "cache_manifest_sha256=$cache_sha" "cache_pilot_report_sha256=$evidence_sha" \
    "wandb_api_base_url=$wandb_api" \
    "nvidia_driver=$(nvidia-smi -i "$gpu" --query-gpu=driver_version --format=csv,noheader)" \
    "memory_used_mib=$memory_used" "utilization_percent=$utilization" \
    "started_utc=$(date -u +%FT%TZ)" "uv=$(uv --version)" > "$output/admission.txt"

export CUDA_VISIBLE_DEVICES="$gpu" CUBLAS_WORKSPACE_CONFIG=:4096:8 WANDB_MODE=online WANDB_ENTITY=cv-final-project
export WANDB_BASE_URL="$wandb_api"
runtime=(uv run --project training --locked --offline --no-sync --extra cu128 python)
stage=runtime
status running null
timeout --kill-after=30s 120s "${runtime[@]}" - <<'PY' > "$output/runtime.json"
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import sys

import cv_final_project
import lightning
import torch

if (torch.__version__ != "2.11.0+cu128" or torch.version.cuda != "12.8"
        or torch.cuda.device_count() != 1 or lightning.__version__ != "2.6.6"
        or metadata.version("wandb") != "0.31.2"
        or not Path(cv_final_project.__file__).resolve().is_relative_to(Path.cwd() / "src")):
    raise SystemExit("prepared runtime differs from the reviewed CUDA stack and source")
print(json.dumps({
    "python": platform.python_version(), "executable": sys.executable,
    "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0), "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
    "lightning": lightning.__version__, "wandb": metadata.version("wandb"),
}))
PY

verify_inputs() {
    printf '%s  %s\n' "$source_sha" "$source" "$cache_sha" "$cache" "$evidence_sha" "$evidence" \
        "$training_lock" training/uv.lock "$plan_sha" "$output/reviewed-plan.json" | sha256sum --check --status
    [[ $(git rev-parse HEAD) == "$head" && -z $(git status --porcelain) \
        && $(cat /proc/sys/kernel/random/boot_id) == "$boot_id" ]]
}

# Synthetic CUDA capacity qualifier uses the resolved fit geometry and performs
# one optimizer step. No samples from any split and no W&B for these probes.
qualification() {
    timeout --kill-after=30s 120s "${runtime[@]}" - "$architecture" "$@" <<'PY'
from dataclasses import replace
import json
import sys

import torch
from torch.nn import functional as F
from cv_final_project.synthetic_single_fit import _new_model
from cv_final_project.synthetic_train import TrainingConfig, _configured_model_settings

model_name, width, depth, reference_width, reference_depth, reference_count = sys.argv[1:]
cfg = TrainingConfig(model_name, 2026, 60, 0.001, 128, 0.1, 2, width=int(width), depth=int(depth))
use_future = model_name == "future_embedding_gru"
settings = _configured_model_settings(cfg, 1024, int(use_future))
torch.use_deterministic_algorithms(True)
scaling = {}
if int(reference_count):
    reference_cfg = replace(cfg, width=int(reference_width), depth=int(reference_depth))
    reference_settings = _configured_model_settings(reference_cfg, 1024, int(use_future))
    reference = _new_model(model_name, reference_settings)
    reference_parameters = sum(p.numel() for p in reference.parameters() if p.requires_grad)
    if reference_parameters != int(reference_count):
        raise SystemExit("scale reference parameter count differs from the reviewed plan")
    scaling["scale_reference"] = {"width": reference_cfg.width, "depth": reference_cfg.depth,
                                  "parameter_count": reference_parameters}
    del reference
torch.manual_seed(cfg.seed)
model = _new_model(model_name, settings)
parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
if scaling:
    ratio = parameter_count / reference_parameters
    if not 1.9 <= ratio <= 2.1:
        raise SystemExit(f"scaled trainable parameter ratio {ratio:.6f} is outside [1.9, 2.1]")
    scaling["scale_parameter_ratio"] = ratio
torch.cuda.reset_peak_memory_stats()
device = torch.device("cuda:0")
model.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
observed = torch.randn(128, 2, 1024, device=device)
target = torch.rand(128, 2, device=device)
prediction = model(observed)
if use_future:
    xy, future = prediction
    if future.shape != (128, 1, 1024):
        raise SystemExit("unexpected auxiliary output shape")
    loss = F.mse_loss(xy, target) + cfg.aux_weight * F.mse_loss(future, torch.randn_like(future))
else:
    xy = prediction
    loss = F.mse_loss(xy, target)
if xy.shape != target.shape or not torch.isfinite(loss):
    raise SystemExit("nonfinite qualification loss or incorrect XY shape")
loss.backward()
if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
    raise SystemExit("missing or nonfinite qualification gradient")
optimizer.step()
torch.cuda.synchronize()
print(json.dumps({
    "status": "passed", "scope": "one CUDA optimizer step with synthetic tensors",
    "observed_shape": list(observed.shape), "model_settings": settings,
    "parameter_count": parameter_count,
    "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
    "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
    **scaling,
}, allow_nan=False))
PY
}

verify_fit() {
    "$python" - "$1" "$architecture" "$2" "$3" "$head" "$source_sha" "$cache_sha" \
        "$epochs" "$stop_on_overfit" <<'PY'
import hashlib
import json
import math
from pathlib import Path
import sys

destination, model, width, depth, head, source_sha, cache_sha, epoch_arg, stop_arg = sys.argv[1:]
epochs = int(epoch_arg)
stop_on_overfit = stop_arg == "1"
destination = Path(destination).resolve()
fit_root = destination / "fit"
report_path = fit_root / "report.json"
raw = report_path.read_bytes()
report = json.loads(raw)
expected_config = {
    "model": model, "seed": 2026, "epochs": epochs, "batch_size": 128, "learning_rate": 0.001,
    "aux_weight": 0.1, "num_workers": 2, "width": int(width), "depth": int(depth),
}
if stop_on_overfit:
    expected_config["stop_on_overfit"] = True
steps_per_epoch = math.ceil(5000 / expected_config["batch_size"])
expected_report = {
    "stage": "fit", "status": "passed", "config": expected_config, "tracking_mode": "online",
    "source_manifest_sha256": source_sha, "cache_manifest_sha256": cache_sha,
    "max_steps": steps_per_epoch * epochs,
    "selection": {"monitor": "validation/mean_xy_error_px", "mode": "min"},
    "split_counts": {"train": 5000, "validation": 2500, "test": 2500},
}
if any(report.get(key) != value for key, value in expected_report.items()):
    raise SystemExit("fit report does not certify the reviewed launch")
if stop_on_overfit:
    rule = {
        "minimum_confirmation_epoch": 40, "block_epochs": 5, "validation_increase_fraction": 0.10,
        "training_decrease_fraction": 0.02, "consecutive_blocks": 3, "metric": "mean_xy_error_px",
    }
    stopping = report.get("stopping")
    if (report.get("overfit_stopping_rule") != rule or not isinstance(stopping, dict)
            or report.get("optimizer") != "Adam" or report.get("validation_every_epochs") != 1):
        raise SystemExit("fit report lacks the reviewed overfit stopping rule")
    block_size = rule["block_epochs"]
    confirmations = rule["consecutive_blocks"]
    earliest = rule["minimum_confirmation_epoch"] + block_size * (confirmations - 1)
    completed = stopping.get("epoch")
    if (type(completed) is not int or not earliest <= completed <= epochs or completed % block_size
            or stopping.get("stopped_early") is not (completed < epochs)):
        raise SystemExit("fit report includes an invalid completed epoch")
    reason = stopping.get("reason")
    if reason == "overfit":
        def checked_block(key):
            block = stopping.get(key, {})
            fields = ("first_epoch", "last_epoch", "training_mean_xy_error_px", "validation_mean_xy_error_px")
            if not isinstance(block, dict) or set(block) != set(fields):
                raise SystemExit("overfit report lacks a complete evidence block")
            first, last, train, validation = (block[field] for field in fields)
            if (type(first) is not int or type(last) is not int or last % block_size
                    or not 1 <= first == last - block_size + 1 <= last <= completed
                    or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
                           for value in (train, validation))):
                raise SystemExit("overfit report has invalid evidence metrics or epoch bounds")
            return last, train, validation

        ref_end, ref_train, ref_val = checked_block("reference_block")
        last_end, last_train, last_val = checked_block("latest_block")
        reported_confirmations = stopping.get("consecutive_confirming_blocks")
        if (last_end != completed or ref_end > last_end - confirmations * block_size
                or type(reported_confirmations) is not int or reported_confirmations != confirmations
                or not last_train < ref_train or last_train > ref_train * (1 - rule["training_decrease_fraction"])
                or not last_val > ref_val or last_val < ref_val * (1 + rule["validation_increase_fraction"])):
            raise SystemExit("reported overfit evidence does not meet the reviewed stopping thresholds")
    elif (reason != "epoch_budget" or completed != epochs
          or set(stopping) != {"reason", "epoch", "stopped_early"}):
        raise SystemExit("fit report includes an invalid stopping reason")
else:
    completed = epochs
optimizer_steps = report.get("optimizer_steps")
if type(optimizer_steps) is not int or optimizer_steps != steps_per_epoch * completed:
    raise SystemExit("fit optimizer steps differ from the completed epoch budget")
if report["environment"].get("git_revision") != head or report["environment"].get("git_dirty") is not False:
    raise SystemExit("fit ran against a different or dirty source revision")
qualification = json.loads((destination / "qualification.json").read_bytes())
if report["model_settings"] != qualification["model_settings"]:
    raise SystemExit("fit geometry differs from its CUDA qualification")
if stop_on_overfit and (qualification.get("status") != "passed" or "scale_reference" not in qualification):
    raise SystemExit("long2x fit requires passing scale qualification evidence")
if "scale_reference" in qualification and report.get("parameter_count") != qualification["parameter_count"]:
    raise SystemExit("fit parameter count differs from its CUDA qualification")
relative = Path(report["selected_checkpoint"])
checkpoint = (fit_root / relative).resolve(strict=True)
if relative.is_absolute() or not checkpoint.is_relative_to(fit_root):
    raise SystemExit("selected checkpoint path escapes the fit directory")
with checkpoint.open("rb") as handle:
    checkpoint_sha = hashlib.file_digest(handle, "sha256").hexdigest()
if checkpoint_sha != report["selected_checkpoint_sha256"]:
    raise SystemExit("selected checkpoint digest differs from the fit report")
score = report["validation_mean_xy_error_px"]
if not math.isfinite(score) or score < 0:
    raise SystemExit("selected validation score is invalid")
run = report["wandb"]
if not run or not run.get("id") or not (run.get("url") or "").startswith(
    "https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/",
):
    raise SystemExit("fit report has no online W&B run for the reviewed project")
receipt = {
    "schema_version": 1, "status": "complete", "model": model, "width": int(width), "depth": int(depth),
    "fit_report": "fit/report.json", "fit_report_sha256": hashlib.sha256(raw).hexdigest(),
    "selected_checkpoint_sha256": checkpoint_sha, "validation_mean_xy_error_px": score,
    "wandb_url": run["url"],
}
if stop_on_overfit:
    receipt.update(stopping=stopping, optimizer_steps=optimizer_steps)
pending = destination / "fit-receipt.tmp"
pending.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
pending.replace(destination / "fit-receipt.json")
PY
}

failures=0
for variant_spec in "${fields[@]:15}"; do
    (( interrupted == 0 )) || exit "$interrupted"
    read -r variant width depth reference_width reference_depth reference_count <<<"$variant_spec"
    destination="$output/$variant"
    mkdir -- "$destination"
    stage="$variant-qualification"
    status running null
    verify_inputs || fail 'immutable fit inputs changed before qualification'
    probe_idle
    rc=0
    qualification "$width" "$depth" "$reference_width" "$reference_depth" "$reference_count" \
        > "$destination/qualification.json" 2> "$destination/qualification.log" || rc=$?
    printf '%s\n' "$rc" > "$destination/qualification.exit"
    (( interrupted == 0 )) || exit "$interrupted"
    if (( rc != 0 )); then
        printf '%s qualification failed with exit %s; see %s\n' "$variant" "$rc" "$destination/qualification.log"
        failures=$((failures + 1))
        continue
    fi

    stage="$variant-fit"
    status running null
    verify_inputs || fail 'immutable fit inputs changed before launch'
    probe_idle
    rc=0
    printf 'Fitting %s %s at width %s, depth %s.\n' "$architecture" "$variant" "$width" "$depth"
    timeout --kill-after=30s "${timeout_seconds}s" "${runtime[@]}" -m cv_final_project.synthetic_train fit \
        --source-manifest "$source" --cache-manifest "$cache" --output "$destination/fit" \
        --model "$architecture" --seed 2026 "${budget_args[@]}" --learning-rate 0.001 --batch-size 128 \
        --aux-weight 0.1 --num-workers 2 --width "$width" --depth "$depth" --device cuda:0 \
        --tracking online --wandb-project synthetic-forecasting --variant "size-$variant" \
        > "$destination/fit.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$destination/fit.exit"
    (( interrupted == 0 )) || exit "$interrupted"
    if (( rc != 0 )); then
        printf '%s fit failed with exit %s; see %s\n' "$variant" "$rc" "$destination/fit.log"
        failures=$((failures + 1))
        continue
    fi
    stage="$variant-verify"
    status running null
    rc=0
    verify_fit "$destination" "$width" "$depth" > "$destination/verify.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$destination/verify.exit"
    if (( rc != 0 )); then
        printf '%s fit evidence failed verification; see %s\n' "$variant" "$destination/verify.log"
        failures=$((failures + 1))
    fi
done
stage=finished
(( failures == 0 )) || fail "$failures candidate attempts failed; inspect the per-variant receipts"
verify_inputs || fail 'immutable fit inputs changed during worker execution'
(( interrupted == 0 )) || exit "$interrupted"
date -u +%FT%TZ > "$output/complete.txt"
printf 'Completed all reviewed %s fits.\n' "$architecture"
