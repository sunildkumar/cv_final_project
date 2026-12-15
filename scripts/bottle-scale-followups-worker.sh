#!/usr/bin/env bash
# Run in a detached session only after host, device and release review.
set -euo pipefail
[[ "$#" == 15 ]] || exit 2
stage=$(realpath "$1")
release=$(realpath "$2")
source_id=$3
host=$4
gpu=$5
uuid=$6
condition=$7
seed=$8
mode=$9
index_sha256=${10}
events_sha256=${11}
labels_sha256=${12}
audit_sha256=${13}
proof=${14}
h2_proof=${15}
[[ "$(hostname -s)" == "$host" && "$gpu" =~ ^[0-9]+$ && "$uuid" =~ ^GPU-[a-f0-9-]+$ ]]
[[ "$condition" =~ ^(legacy|expanded|large)$ && "$seed" =~ ^202[678]$ && "$mode" =~ ^(qualify|fit)$ ]]
cd "$(dirname "$0")/.."
[[ "$(git rev-parse HEAD)" == "$source_id" && -z "$(git status --porcelain)" ]]
[[ "$(sha256sum training/uv.lock | cut -d' ' -f1)" == e551df019d89cb3c744a7c8fd061d56020af8f01283a7b6a5fe4c251652b3664 ]]

host_lock=/run/lock/cv-final-project-$uuid.lock
project_lock="$HOME/.local/share/cv_final_project/gpu-leases/$uuid.lock"
[[ -f "$project_lock" ]]
if [[ ! -e "$host_lock" ]]; then
    (umask 077; set -o noclobber; : > "$host_lock")
fi
[[ -f "$host_lock" && ! -L "$host_lock" && -O "$host_lock" ]]
exec 8<>"$host_lock" 9<>"$project_lock"
flock -n 8
flock -n 9
[[ "$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)" == "$uuid" ]]
apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)
used=$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader)
[[ -z "$apps" && "$used" =~ ^[0-9]+$ && "$used" -le 100 ]]

tag="$condition-seed$seed"
output="$stage/$tag"
qualification="$stage/$tag-qualification"
receipt_root="$stage/receipts"
if [[ "$mode" == qualify ]]; then
    output="$qualification"
    extra=(--qualify)
else
    [[ "$proof" =~ ^[a-f0-9]{64}$ ]]
    grep -Fxq "exit=0" "$receipt_root/$tag-qualify/finish"
    grep -Fxq "uuid=$uuid" "$receipt_root/$tag-qualify/start"
    grep -Fxq "source=$source_id" "$receipt_root/$tag-qualify/start"
    extra=(--qualification "$qualification" --qualification-sha256 "$proof")
fi
if [[ "$condition" == large ]]; then
    [[ "$h2_proof" =~ ^[a-f0-9]{64}$ ]]
    extra+=(--h2-proof "$stage/h2-proof.json" --h2-proof-sha256 "$h2_proof")
fi
[[ ! -e "$output" ]]
mkdir -p "$receipt_root"
receipt="$receipt_root/$tag-$mode"
mkdir "$receipt"
printf '%s\n' "pid=$$" "start=$(cut -d ' ' -f22 /proc/$$/stat)" "boot=$(cat /proc/sys/kernel/random/boot_id)" \
    "host=$host" "index=$gpu" "uuid=$uuid" "source=$source_id" "mode=$mode" "proof=$proof" \
    "index_sha256=$index_sha256" "events_sha256=$events_sha256" "labels_sha256=$labels_sha256" \
    "audit_sha256=$audit_sha256" "h2_proof_sha256=$h2_proof" "utc=$(date -u -Is)" > "$receipt/start"
trap 'printf "exit=%s\nutc=%s\n" "$?" "$(date -u -Is)" > "$receipt/finish"' EXIT
set -a
source ~/cv_final_project/.env
set +a
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-lightning-cu128"
export WANDB_ENTITY=cv-final-project WANDB_DISABLE_CODE=true WANDB_CONSOLE=off
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
"$uv" run --project training --locked --no-sync python -u -m cv_final_project.bottle_scale_followups \
    "$condition" "$release" "$HOME/cv-bottle-stream-pilot/outputs/pilot" \
    "$HOME/cv-bottle-raw-cache/outputs/v1/pooled" "$output" \
    --device cuda --seed "$seed" --index-sha256 "$index_sha256" --events-sha256 "$events_sha256" \
    --labels-sha256 "$labels_sha256" --audit-sha256 "$audit_sha256" "${extra[@]}" > "$receipt/worker.log" 2>&1
