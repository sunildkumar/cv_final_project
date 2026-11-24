#!/usr/bin/env bash
# Run the reviewed four-model pilot on floodcity's physical GPU 0.
set -euo pipefail

fail() { printf 'pilot training: %s\n' "$*" >&2; exit 1; }
[[ $# == 3 ]] || fail 'usage: training/run_pilot.sh GPU_UUID PLAN_JSON PLAN_SHA256'
gpu_uuid=$1
[[ $gpu_uuid =~ ^GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ]] || fail 'expected a physical GPU UUID'
[[ $(hostname -s) == floodcity ]] || fail 'this launch path is restricted to floodcity'
[[ $3 =~ ^[0-9a-f]{64}$ ]] || fail 'expected the reviewed plan SHA-256'
[[ $(git rev-parse --show-toplevel) == "$PWD" && -f training/uv.lock ]] || fail 'run from the repository root'
[[ -z $(git status --porcelain) ]] || fail 'checkout must be clean'
[[ -n ${UV_PROJECT_ENVIRONMENT:-} && -x $UV_PROJECT_ENVIRONMENT/bin/python ]] || fail 'set UV_PROJECT_ENVIRONMENT to the prepared training venv'
export UV_PROJECT_ENVIRONMENT
UV_PROJECT_ENVIRONMENT=$(realpath -e -- "$UV_PROJECT_ENVIRONMENT")
python=$UV_PROJECT_ENVIRONMENT/bin/python
plan=$(realpath -e -- "$2")
head=$(git rev-parse HEAD)
boot_id=$(cat /proc/sys/kernel/random/boot_id)

# Read metadata and stat payloads before claiming the GPU. Read no test arrays.
settings=$("$python" - "$plan" "$3" "$head" "$gpu_uuid" "$boot_id" <<'PY'
import hashlib
import json
from collections import Counter
from pathlib import Path
import shutil
import sys

plan_path, expected_plan_hash, head, gpu_uuid, boot_id = sys.argv[1:]

def require(condition, message):
    if not condition:
        raise SystemExit(f"pilot plan: {message}")

def manifest(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()

def path_from(plan, key, *, exists=True):
    value = plan[key]
    require(isinstance(value, str) and Path(value).is_absolute(), f"{key} must be absolute")
    return Path(value).resolve(strict=exists)

plan, raw_hash = manifest(Path(plan_path))
require(raw_hash == expected_plan_hash, "raw plan hash differs from review")
require(plan["schema_version"] == 1, "unsupported schema")
require(plan["expected_commit"] == head, "reviewed commit is not checked out")
require(plan["gpu_uuid"] == gpu_uuid and plan["boot_id"] == boot_id, "device or boot differs from review")
require(bool(plan["lease_release_receipt"].strip()), "expected prior lease release receipt")
require(
    hashlib.sha256(Path("training/uv.lock").read_bytes()).hexdigest() == plan["training_lock_sha256"],
    "training lock differs from review",
)
source = path_from(plan, "source_manifest")
cache = path_from(plan, "cache_manifest")
cache_report = path_from(plan, "cache_pilot_report")
output = path_from(plan, "output_root", exists=False)
require(not output.exists() and output.parent.is_dir(), "output must be a fresh directory under an existing parent")
require(
    not any(output.is_relative_to(path.parent) for path in (source, cache, cache_report)),
    "output must be outside the source and cache artifacts",
)
require(type(plan["minimum_free_bytes"]) is int and plan["minimum_free_bytes"] > 0, "invalid disk budget")
free_bytes = shutil.disk_usage(output.parent).free
require(free_bytes >= plan["minimum_free_bytes"], f"output filesystem has only {free_bytes} free bytes")
source_json, source_hash = manifest(source)
cache_json, cache_hash = manifest(cache)
cache_evidence, cache_evidence_hash = manifest(cache_report)
require(source_hash == plan["source_manifest_sha256"], "source manifest hash differs from review")
require(cache_hash == plan["cache_manifest_sha256"], "cache manifest hash differs from review")
require(cache_evidence_hash == plan["cache_pilot_report_sha256"], "cache report hash differs from review")
require(
    cache_evidence.get("mode") == "full" and cache_evidence.get("status") == "complete"
    and cache_evidence.get("cache_manifest_sha256") == cache_hash
    and cache_evidence.get("source_manifest_sha256") == source_hash,
    "cache report must certify the exact completed full cache",
)
counts = {"train": 5000, "validation": 2500, "test": 2500}
require(plan["split_counts"] == counts and cache_evidence.get("split_counts") == counts, "incorrect pilot counts")
require(
    cache_json.get("source_manifest_sha256") == source_hash
    and cache_json.get("model_id") == "facebook/vjepa2-vitl-fpc64-256"
    and cache_json.get("model_revision") == plan["cache_model_revision"]
    and cache_json.get("embedding_width") == 1024 and cache_json.get("include_future") is True
    and "partial_benchmark" not in cache_json,
    "cache does not match reviewed encoder inputs",
)
source_ids, cache_ids, files = {}, {}, set()
for source_item in source_json["records"]:
    identity = source_item["sample_id"]
    require(identity not in source_ids, "duplicate source sample")
    source_ids[identity] = (source_item["split"], source_item["trajectory_id"])
for cache_item in cache_json["records"]:
    identity = cache_item["sample_id"]
    require(identity not in cache_ids, "duplicate cache sample")
    cache_ids[identity] = (cache_item["split"], cache_item["trajectory_id"])
    file = Path(cache_item["file"])
    payload = (cache.parent / file).resolve()
    require(
        not file.is_absolute() and ".." not in file.parts and payload.is_relative_to(cache.parent)
        and payload not in files and payload.is_file() and payload.stat().st_size > 0,
        f"missing, invalid or duplicate cache payload for {identity}",
    )
    files.add(payload)
require(
    source_ids == cache_ids and Counter(split for split, _ in source_ids.values()) == counts,
    "source/cache membership or split counts differ",
)
configuration = {
    "seed": 2026, "epochs": 20, "batch_size": 128,
    "learning_rate": 0.001, "aux_weight": 0.1,
}
require(all(plan.get(key) == value for key, value in configuration.items()), "settings differ from reviewed S5c protocol")
for key in ("fit_timeout_seconds", "test_timeout_seconds", "num_workers"):
    minimum = 0 if key == "num_workers" else 1
    require(type(plan[key]) is int and plan[key] >= minimum, f"invalid {key}")
require(plan["tracking"] in {"online", "offline"}, "tracking must be online or offline")
require(bool(plan["wandb_project"].strip()), "W&B project must be recorded")
canonical = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
for value in (
    source, source_hash, cache, cache_hash, output, plan["seed"], plan["epochs"],
    plan["batch_size"], plan["learning_rate"], plan["aux_weight"], plan["num_workers"],
    plan["fit_timeout_seconds"], plan["test_timeout_seconds"], plan["tracking"],
    plan["wandb_project"], hashlib.sha256(canonical).hexdigest(), free_bytes,
):
    line = str(value)
    require(not any(ord(character) < 32 for character in line), "control character in plan value")
    print(line)
PY
) || fail 'reviewed plan preflight failed'
fields=()
while IFS= read -r line; do fields+=("$line"); done <<<"$settings"
[[ ${#fields[@]} == 17 ]] || fail 'incomplete plan preflight'
source=${fields[0]}
source_hash=${fields[1]}
cache=${fields[2]}
cache_hash=${fields[3]}
output=${fields[4]}
seed=${fields[5]}
epochs=${fields[6]}
batch_size=${fields[7]}
learning_rate=${fields[8]}
aux_weight=${fields[9]}
workers=${fields[10]}
fit_timeout=${fields[11]}
test_timeout=${fields[12]}
tracking=${fields[13]}
project=${fields[14]}

# Share the existing lock with earlier encoder-cache and qualification workers.
lock="/run/lock/cv-final-project-${gpu_uuid}.lock"
exec 9>>"$lock"
flock --nonblock 9 || fail "GPU reservation is held: $gpu_uuid"
device=$(nvidia-smi -i "$gpu_uuid" --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
IFS=, read -r index actual_uuid memory_used utilization <<<"${device//[[:space:]]/}"
[[ $index == 0 && $actual_uuid == "$gpu_uuid" ]] || fail 'expected qualified physical GPU 0'
apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits)
if awk -F, -v gpu="$gpu_uuid" '$1 == gpu {found=1} END {exit !found}' <<<"$apps"; then
    fail 'approved GPU already has compute processes'
fi
[[ $memory_used =~ ^[0-9]+$ && $utilization =~ ^[0-9]+$ ]] || fail 'GPU occupancy readings unavailable'
(( memory_used <= 64 && utilization == 0 )) || fail 'approved GPU shows residual memory use or activity'

mkdir -- "$output"
exec > >(tee "$output/launcher.log") 2>&1
trap 'printf "pilot training: launcher failed at line %s (exit %s)\n" "$LINENO" "$?" >&2' ERR
cp -- "$plan" "$output/reviewed-plan.json"
printf '%s  %s\n' "$3" "$output/reviewed-plan.json" | sha256sum --check --status
printf '%s\n' "host=$(hostname)" "boot_id=$boot_id" "source_commit=$head" "gpu_uuid=$gpu_uuid" \
    "nvidia_driver=$(nvidia-smi -i "$gpu_uuid" --query-gpu=driver_version --format=csv,noheader)" \
    "launcher_pid=$$" "launcher_start_ticks=$(awk '{print $22}' "/proc/$$/stat")" \
    "lock=$lock" "memory_used_mib=$memory_used" "utilization_percent=$utilization" \
    "plan_file_sha256=$3" "plan_canonical_sha256=${fields[15]}" "output_free_bytes=${fields[16]}" \
    "started_utc=$(date -u +%FT%TZ)" "uv=$(uv --version)" > "$output/admission.txt"

export CUDA_VISIBLE_DEVICES="$gpu_uuid" CUBLAS_WORKSPACE_CONFIG=:4096:8 WANDB_MODE="$tracking"
runtime=(uv run --project training --locked --offline --no-sync --extra cu128 python)
timeout --kill-after=30s 120s "${runtime[@]}" - <<'PY' > "$output/runtime.json"
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import sys
import cv_final_project
import torch
import lightning

if (
    torch.__version__ != "2.11.0+cu128" or torch.version.cuda != "12.8"
    or torch.cuda.device_count() != 1 or metadata.version("lightning") != "2.6.6"
    or metadata.version("wandb") != "0.31.2"
    or not Path(cv_final_project.__file__).resolve().is_relative_to(Path.cwd() / "src")
):
    raise SystemExit("prepared runtime does not match the reviewed CUDA stack and source")
print(json.dumps({
    "python": platform.python_version(), "executable": sys.executable, "torch": str(torch.__version__),
    "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
    "lightning": lightning.__version__, "wandb": metadata.version("wandb"),
}))
PY

models=(current_clip_mlp causal_gru future_embedding_gru causal_transformer)
runner=("${runtime[@]}" -m cv_final_project.synthetic_train)
common=(--source-manifest "$source" --cache-manifest "$cache" --device cuda:0
        --tracking "$tracking" --wandb-project "$project")
verify_inputs() {
    printf '%s  %s\n' "$source_hash" "$source" "$cache_hash" "$cache" | sha256sum --check --status
    [[ $(git rev-parse HEAD) == "$head" && -z $(git status --porcelain) ]]
}
for model in "${models[@]}"; do
    verify_inputs
    printf 'pilot training: fit %s\n' "$model"
    timeout --kill-after=30s "${fit_timeout}s" "${runner[@]}" fit "${common[@]}" \
        --model "$model" --output "$output/$model/fit" --seed "$seed" --epochs "$epochs" \
        --batch-size "$batch_size" --learning-rate "$learning_rate" --aux-weight "$aux_weight" \
        --num-workers "$workers"
done

# Bind every passing validation selection and checkpoint before any test command.
"$python" - "$output" "$source_hash" "$cache_hash" "$workers" "${models[@]}" <<'PY'
import hashlib
import json
import math
from pathlib import Path
import sys

output, source_hash, cache_hash, workers, *models = sys.argv[1:]
output = Path(output)
binding = []
for model in models:
    report = output / model / "fit/report.json"
    raw = report.read_bytes()
    data = json.loads(raw)
    relative_checkpoint = Path(data["selected_checkpoint"])
    checkpoint = (report.parent / relative_checkpoint).resolve()
    expected_config = {
        "model": model, "seed": 2026, "epochs": 20, "batch_size": 128,
        "learning_rate": 0.001, "aux_weight": 0.1, "num_workers": int(workers),
    }
    if (
        data.get("stage") != "fit" or data.get("status") != "passed"
        or data.get("config") != expected_config or data.get("optimizer_steps") != 800
        or data.get("selection") != {"monitor": "validation/mean_xy_error_px", "mode": "min"}
        or not math.isfinite(data["validation_mean_xy_error_px"])
        or data.get("source_manifest_sha256") != source_hash
        or data.get("cache_manifest_sha256") != cache_hash
        or relative_checkpoint.is_absolute() or not checkpoint.is_relative_to(report.parent)
    ):
        raise SystemExit(f"{model}: validation-selection pretest gate failed")
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if checkpoint_hash != data["selected_checkpoint_sha256"]:
        raise SystemExit(f"{model}: checkpoint differs from its fit report")
    binding.append({
        "model": model, "fit_report": str(report.relative_to(output)),
        "fit_report_sha256": hashlib.sha256(raw).hexdigest(),
        "checkpoint": str(checkpoint.relative_to(output)), "checkpoint_sha256": checkpoint_hash,
    })
with (output / "validation-selections.json").open("x") as handle:
    json.dump(binding, handle, indent=2, allow_nan=False)
    handle.write("\n")
with (output / "validation-selections.sha256").open("x") as handle:
    for row in binding:
        handle.write(f"{row['fit_report_sha256']}  {row['fit_report']}\n")
        handle.write(f"{row['checkpoint_sha256']}  {row['checkpoint']}\n")
PY
selection_binding=$(sha256sum "$output/validation-selections.sha256")

for model in "${models[@]}"; do
    verify_inputs
    printf '%s\n' "$selection_binding" | sha256sum --check --status
    (cd "$output" && sha256sum --check --status validation-selections.sha256)
    printf 'pilot training: test %s\n' "$model"
    timeout --kill-after=30s "${test_timeout}s" "${runner[@]}" test "${common[@]}" \
        --fit-report "$output/$model/fit/report.json" --output "$output/$model/test"
done
printf 'pilot training: all four fits and test evaluations completed\n'
date -u +%FT%TZ > "$output/complete.txt"
