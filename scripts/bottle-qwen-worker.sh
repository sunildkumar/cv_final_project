#!/usr/bin/env bash
# Launch through tmux from the frozen checkout. The exclusive locks span all GPU work.
set -euo pipefail
[[ $# == 8 ]]
phase=$1
index=$2
size=$3
mode=$4
stage=$(realpath "$5")
source=$6
out=$7
receipt=$8
host=$(hostname -s)
case "$host:$index" in
    floodcity:0) uuid=GPU-99a8056a-a202-2247-a469-58244896e077 ;;
    floodcity:2) uuid=GPU-8a91270a-7895-efc2-ee25-18d4439e055e ;;
    floodcity:1) uuid=GPU-f38c793b-d973-d002-d3fa-bf991b31a8c2 ;;
    floodcity:3) uuid=GPU-92398c78-80cc-ead6-a07d-fd5a72dc152f ;;
    bumbershoot2:0) uuid=GPU-e2e1e952-fb87-773e-ce18-ef4b1fe0acb6 ;;
    bumbershoot2:1) uuid=GPU-78f61f97-3526-216d-f682-95adf299afe8 ;;
    *) exit 2 ;;
esac
[[ "$size" == 0.8B || "$size" == 2B || "$size" == 4B || "$size" == 9B || "$size" == 27B ]]
[[ "$mode" == video || ( "$mode" == image && "$size" == 4B ) ]]
[[ "$phase" == smoke || "$phase" == validation || "$phase" == assessment || ( "$phase" == qa && "$size" == 4B ) ]]
cd "$(dirname "$0")/.."
[[ "$(git rev-parse HEAD)" == "$source" && -z "$(git status --porcelain)" ]]
[[ -f "$stage/runtime-ready" ]]
runtime="$stage/runtime/bin/python"
model=$(cat "$stage/snapshot-$size")
[[ -d "$model" ]]
runtime_hash=$(sha256sum "$stage/runtime-freeze.txt" | cut -d' ' -f1)
inputs="$stage/inputs"
extra=()
manifest=none
if [[ "$phase" == validation || "$phase" == assessment ]]; then
    if [[ "$phase" == assessment ]]; then
        inputs=$(realpath "$BOTTLE_QWEN_ASSESSMENT_INPUTS")
    fi
    proof="$receipt"
    [[ -f "$proof/worker.finish" ]] && grep -qx 'exit=0' "$proof/worker.finish"
    grep -qx "uuid=$uuid" "$proof/worker.start"
    grep -qx "source=$source" "$proof/worker.start"
    grep -qx "size=$size" "$proof/worker.start"
    grep -qx "mode=$mode" "$proof/worker.start"
    grep -qx "runtime_sha256=$runtime_hash" "$proof/worker.start"
    [[ -s "$proof/result/finish.json" ]]
    manifest=$(sha256sum "$inputs/$phase.json" | cut -d' ' -f1)
    if [[ "$phase" == assessment ]]; then
        [[ "$manifest" == "$BOTTLE_QWEN_ASSESSMENT_MANIFEST_SHA256" ]]
    else
        [[ "$manifest" == "$(cat "$stage/validation.sha256")" ]]
    fi
    extra=(--manifest-hash "$manifest")
fi
host_lock="/run/lock/cv-final-project-$uuid.lock"
project_lock="$HOME/.local/share/cv_final_project/gpu-leases/$uuid.lock"
[[ -f "$host_lock" && ! -L "$host_lock" && -O "$host_lock" ]]
[[ -f "$project_lock" && ! -L "$project_lock" && -O "$project_lock" ]]
exec 8<>"$host_lock" 9<>"$project_lock"
flock -n 8
flock -n 9
[[ "$(nvidia-smi -i "$index" --query-gpu=uuid --format=csv,noheader)" == "$uuid" ]]
apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)
used=$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits)
[[ -z "$apps" && "$used" =~ ^[0-9]+$ && "$used" -le 100 ]]
# Start TERM early enough for KILL escalation to finish by 06:55 America/New_York.
cutoff=$(date -u -d "${BOTTLE_QWEN_CUTOFF_UTC:-2026-12-16 11:54:35 UTC}" +%s)
seconds=$((cutoff - $(date +%s)))
(( seconds > 0 ))
mkdir "$out"
printf '%s\n'   "pid=$$" "start_ticks=$(cut -d ' ' -f22 /proc/$$/stat)"   "boot=$(cat /proc/sys/kernel/random/boot_id)" "host=$host" "index=$index" "uuid=$uuid"   "phase=$phase" "size=$size" "mode=$mode" "source=$source" "model_snapshot=$model"   "runtime_sha256=$runtime_hash" "manifest_sha256=$manifest" "prior_smoke=$receipt"   "started_utc=$(date -u -Is)" "cutoff_utc=$(date -u -d "@$cutoff" -Is)" "initial_memory_mib=$used" > "$out/worker.start"
trap 'printf "exit=%s\nreleased_utc=%s\n" "$?" "$(date -u -Is)" > "$out/worker.finish"' EXIT
if [[ "$phase" == validation || "$phase" == assessment ]]; then
    set -a
    source "$HOME/cv_final_project/.env"
    set +a
fi
# vLLM 0.17.1 NVML inspection parses the visible ID as a decimal ordinal.
# The runner cross-checks torch's logical device UUID before importing vLLM.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$index" BOTTLE_QWEN_GPU_UUID="$uuid"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_NO_USAGE_STATS=1
export WANDB_ENTITY=cv-final-project WANDB_DISABLE_CODE=true WANDB_CONSOLE=off
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
if [[ "$phase" == qa ]]; then
    command=(scripts/audit-bottle-qwen-echo.py "$mode" "$model" "$inputs" "$out/result")
else
    command=(scripts/bottle-qwen.py "$phase" "$size" "$mode" "$model" "$inputs" "$out/result" "${extra[@]}")
fi
timeout --signal=TERM --kill-after=20s "${seconds}s" "$runtime" -u "${command[@]}" > "$out/worker.log" 2>&1
