#!/usr/bin/env bash
# Run in a fresh tmux pane with the experiment's frozen source and output.
set -euo pipefail
[[ $# -ge 5 ]]
source_revision=$1
gpu=$2
uuid=$3
mode=$4
output=$5
shift 5
[[ "$(hostname -s)" == bumbershoot2 ]]
case "$gpu:$uuid" in
    0:GPU-e2e1e952-fb87-773e-ce18-ef4b1fe0acb6|1:GPU-78f61f97-3526-216d-f682-95adf299afe8) ;;
    *) exit 2 ;;
esac
cd "$(dirname "$0")/.."
[[ "$(git rev-parse HEAD)" == "$source_revision" && -z "$(git status --porcelain)" ]]
host_lock=/run/lock/cv-final-project-$uuid.lock
project_lock="$HOME/.local/share/cv_final_project/gpu-leases/$uuid.lock"
for lock in "$host_lock" "$project_lock"; do
    [[ -f "$lock" && ! -L "$lock" && -O "$lock" ]]
done
exec 8<>"$host_lock" 9<>"$project_lock"
flock -n 8
flock -n 9
[[ "$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)" == "$uuid" ]]
apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)
used=$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits)
[[ -z "$apps" && "$used" =~ ^[0-9]+$ && "$used" -le 100 ]]
deadline=$(date -u -d '2026-12-16 11:54:30 UTC' +%s)
remaining=$((deadline - $(date +%s)))
(( remaining > 0 ))
mkdir "$output"
output=$(realpath "$output")
printf '%s\n' "pid=$$" "start=$(cut -d ' ' -f22 /proc/$$/stat)" "boot=$(cat /proc/sys/kernel/random/boot_id)" \
    "host=$(hostname -s)" "uuid=$uuid" "index=$gpu" "mode=$mode" "source=$source_revision" \
    "utc=$(date -u -Is)" "host_lock=$host_lock" "project_lock=$project_lock" > "$output/start"
nvidia-smi -i "$uuid" --query-gpu=name,driver_version,memory.total --format=csv,noheader >> "$output/start"
trap 'printf "exit=%s utc=%s\n" "$?" "$(date -u -Is)" > "$output/finish"' EXIT
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
raw="$HOME/cv-bottle-raw-cache/outputs/v1"
pilot="$HOME/cv-bottle-stream-pilot/outputs/pilot"
case "$mode" in
    smoke|extract)
        [[ "$(sha256sum encoder-cu128/uv.lock | cut -d' ' -f1)" == f6e60c32fcc744dc69b499b242f151e9c9090842bb99a846ce1f8d1944433fc7 ]]
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
        export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-encoder-parallel-cu128"
        timeout -k 15 "$remaining" "$uv" run --project encoder-cu128 --locked --no-sync python -u \
            -m cv_final_project.bottle_paper_cache "$raw" "$pilot" "$output" "$mode" "$gpu" > "$output/worker.log" 2>&1
        ;;
    budget-smoke|budget-fit)
        [[ "$(sha256sum training/uv.lock | cut -d' ' -f1)" == e551df019d89cb3c744a7c8fd061d56020af8f01283a7b6a5fe4c251652b3664 ]]
        export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-lightning-cu128"
        set -a
        source "$HOME/cv_final_project/.env"
        set +a
        export WANDB_ENTITY=cv-final-project WANDB_CONSOLE=off WANDB_DISABLE_CODE=true
        smoke=()
        if [[ "$mode" == budget-smoke ]]; then smoke=(--smoke); fi
        timeout -k 15 "$remaining" "$uv" run --project training --locked --no-sync python -u \
            -m cv_final_project.bottle_paper_fit "$raw" "$pilot" "$output" "$@" "${smoke[@]}" > "$output/worker.log" 2>&1
        ;;
    *)
        exit 2
        ;;
esac
