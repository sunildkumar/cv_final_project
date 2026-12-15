#!/usr/bin/env bash
# Run inside a new tmux session in a pinned checkout on the named host.
set -euo pipefail
[[ $# == 6 ]] || exit 2
stage=$(realpath "$1")
digest=$2
source=$3
gpu=$4
uuid=$5
mode=$6
host=$(hostname -s)
case "$host:$gpu" in
    floodcity:[0-3]|bumbershoot1:[0-3]|bumbershoot2:[01]) ;;
    *) exit 2 ;;
esac
[[ "$mode" == qualify || "$mode" == build ]]
[[ "$uuid" =~ ^GPU-[a-f0-9-]+$ ]]
cd "$(dirname "$0")/.."
[[ "$(git rev-parse HEAD)" == "$source" && -z "$(git status --porcelain)" ]]
[[ "$(sha256sum "$stage/plan.json" | cut -d' ' -f1)" == "$digest" ]]
[[ "$(sha256sum encoder-cu128/uv.lock | cut -d' ' -f1)" == f6e60c32fcc744dc69b499b242f151e9c9090842bb99a846ce1f8d1944433fc7 ]]
host_lock=/run/lock/cv-final-project-$uuid.lock
project_lock="$HOME/.local/share/cv_final_project/gpu-leases/$uuid.lock"
[[ -f "$project_lock" ]]
# Host locks disappear on boot. Create exclusively if absent, never truncate.
if [[ ! -e "$host_lock" ]]; then
    (umask 077; set -o noclobber; : > "$host_lock")
fi
[[ -f "$host_lock" && ! -L "$host_lock" && -O "$host_lock" ]]
exec 8<>"$host_lock" 9<>"$project_lock"
flock -n 8
flock -n 9
[[ "$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)" == "$uuid" ]]
apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)
used=$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits)
[[ -z "$apps" && "$used" =~ ^[0-9]+$ && "$used" -le 100 ]]
run=$(mktemp -d "$stage/$host-$gpu-$mode.XXXXXX")
printf '%s\n' "pid=$$" "start=$(cut -d ' ' -f22 /proc/$$/stat)" "boot=$(cat /proc/sys/kernel/random/boot_id)" \
  "host=$host" "index=$gpu" "uuid=$uuid" "source=$source" "plan=$digest" "mode=$mode" \
  "utc=$(date -u -Is)" "host_lock=$host_lock" "project_lock=$project_lock" > "$run/start"
echo "$run"
nvidia-smi -i "$uuid" --query-gpu=name,driver_version,memory.total --format=csv,noheader >> "$run/start"
trap 'printf "exit=%s utc=%s\n" "$?" "$(date -u -Is)" > "$run/finish"' EXIT
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-encoder-parallel-cu128"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
"$uv" run --project encoder-cu128 --locked --no-sync python -u -m cv_final_project.video.bottle_scale3_cache \
  "$mode" "$stage" "$digest" --run "$run" > "$run/worker.log" 2>&1
