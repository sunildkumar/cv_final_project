#!/usr/bin/env bash
# Execute frozen CPU classifiers and CUDA FP32 budget controls under BS2 locks.
set -euo pipefail
[[ $# == 8 ]] || exit 2
mode=$1
output=$2
gpu=$3
uuid=$4
source=$5
stage=$6
freeze=$7
release=$8
[[ "$(hostname -s)" == bumbershoot2 ]]
[[ "$gpu" =~ ^[01]$ && "$uuid" =~ ^GPU-[a-f0-9-]+$ ]]
cd "$(dirname "$0")/.."
[[ "$(git rev-parse HEAD)" == "$source" && -z "$(git status --porcelain)" ]]
host_lock=/run/lock/cv-final-project-$uuid.lock
project_lock="$HOME/.local/share/cv_final_project/gpu-leases/$uuid.lock"
[[ -f "$host_lock" && ! -L "$host_lock" && -O "$host_lock" && -f "$project_lock" ]]
exec 8<>"$host_lock" 9<>"$project_lock"
flock -n 8
flock -n 9
[[ "$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)" == "$uuid" ]]
apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)
used=$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits)
[[ -z "$apps" && "$used" =~ ^[0-9]+$ && "$used" -le 100 ]]
set -o noclobber
printf '%s\n' "pid=$$" "host=$(hostname -s)" "uuid=$uuid" "source=$source" "utc=$(date -u -Is)" > "$output.start"
trap 'printf "exit=%s utc=%s\n" "$?" "$(date -u -Is)" > "$output.finish"' EXIT
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONPATH="$PWD/src"
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-lightning-cu128"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
args=()
if [[ "$mode" == assessment ]]; then
    args=(--stage "$stage" --freeze "$freeze" --release "$release")
else
    [[ "$mode" == development ]]
fi
"$uv" run --project training --locked --no-sync python -u -m cv_final_project.bottle_holdout_score \
    "$mode" "$output" --budget-device cuda:0 "${args[@]}" > "$output.log" 2>&1
