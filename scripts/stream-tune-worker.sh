#!/usr/bin/env bash
# Run inside a new tmux session in a pinned checkout on the named host.
set -euo pipefail
[[ $# == 7 ]] || exit 2
stage=$(realpath "$1")
method=$2
source=$3
gpu=$4
uuid=$5
mode=$6
proof=$7
host=$(hostname -s)
case "$host:$gpu" in
    bumbershoot1:[0-3]|bumbershoot2:[01]) ;;
    *) exit 2 ;;
esac
[[ "$mode" == qualify || "$mode" == build ]]
[[ "$uuid" =~ ^GPU-[a-f0-9-]+$ ]]
cd "$(dirname "$0")/.."
[[ "$(git rev-parse HEAD)" == "$source" && -z "$(git status --porcelain)" ]]

[[ "$(sha256sum training/uv.lock | cut -d' ' -f1)" == e551df019d89cb3c744a7c8fd061d56020af8f01283a7b6a5fe4c251652b3664 ]]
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
case "$host:$gpu:$method" in
    bumbershoot1:0:current|bumbershoot1:1:mlp|bumbershoot1:2:guided|bumbershoot1:3:cvae|bumbershoot2:0:direct|bumbershoot2:1:transformer) ;;
    *) exit 2 ;;
esac
args=()
if [[ "$mode" == qualify ]]; then
    args=(--qualify)
else
    q="$stage/$method-qualify"
    grep -Fxq "uuid=$uuid" "$q/start"
    grep -Fxq "source=$source" "$q/start"
    grep -Fxq "exit=0" "$q/finish"
    [[ "$(sha256sum "$q/qualified.json" | cut -d' ' -f1)" == "$proof" ]]
fi
out="$stage/$method-$mode"
mkdir "$out"
printf '%s\n' "pid=$$" "start=$(cut -d ' ' -f22 /proc/$$/stat)" "boot=$(cat /proc/sys/kernel/random/boot_id)" \
  "host=$host" "index=$gpu" "uuid=$uuid" "source=$source" "mode=$mode" "proof=$proof" \
  "utc=$(date -u -Is)" > "$out/start"
trap 'printf "exit=%s\nutc=%s\n" "$?" "$(date -u -Is)" > "$out/finish"' EXIT
set -a
source ~/cv_final_project/.env
set +a
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-lightning-cu128"
export WANDB_ENTITY=cv-final-project WANDB_DISABLE_CODE=true WANDB_CONSOLE=off
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
"$uv" run --project training --locked --no-sync python -u -m cv_final_project.stream_tune \
 "$method" ~/cv-bottle-stream-pilot/outputs/pilot ~/cv-bottle-raw-cache/outputs/v1/pooled \
 "$out" "${args[@]}" > "$out/worker.log" 2>&1
