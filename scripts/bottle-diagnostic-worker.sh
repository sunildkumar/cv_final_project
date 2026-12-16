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
    bumbershoot2:[01]) ;;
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
    bumbershoot2:0:horizon|bumbershoot2:1:spatial) ;;
    *) exit 2 ;;
esac
if [[ "$mode" == build ]]; then
    q="$stage/$method-qualify"
    grep -Fxq "uuid=$uuid" "$q/start"
    grep -Fxq "source=$source" "$q/start"
    grep -Fxq "exit=0" "$q/finish"
    [[ "$(sha256sum "$q/proof.json" | cut -d' ' -f1)" == "$proof" ]]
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
run() {
    "$uv" run --project training --locked --no-sync python -u "$@"
}
pooled="$HOME/cv-bottle-raw-cache/outputs/v1/pooled"
events="$HOME/cv-bottle-raw-events/outputs/events.json"
audit="$HOME/cv-bottle-fit-audit/outputs"
exec >"$out/worker.log" 2>&1
if [[ "$method" == horizon ]]; then
    for h in 40 10 20 60 80; do
        for seed in 2026 2027 2028; do
            dest="$stage/h$h-seed$seed"
            extra=()
            if [[ "$h" == 40 ]]; then
                extra=(--reference "$audit/current-build" "$audit/mlp-build")
            fi
            if [[ "$seed" == 2026 && "$h" == 40 && "$mode" == build ]]; then
                cmp "$q/proof.json" "$dest/results.json"
                continue
            fi
            run scripts/bottle-horizons.py "$pooled" "$events" "$dest" --horizon "$h" --seed "$seed" --device cuda "${extra[@]}"
            if [[ "$mode" == qualify ]]; then
                cp "$dest/results.json" "$out/proof.json"
                exit 0
            fi
        done
    done
    run scripts/summarize-bottle-horizons.py "$stage" > "$out/summary.json"
else
    run -m cv_final_project.bottle_spatial "$HOME/cv-bottle-stream-pilot/outputs/pilot" "$pooled" "$out" "$mode"
fi
