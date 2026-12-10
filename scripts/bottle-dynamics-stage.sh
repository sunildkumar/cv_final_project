#!/usr/bin/env bash
set -euo pipefail

# Run from a pinned normal clone on the assigned host. The stage's output directory
# must be new. Keep the terminal log alongside the admission directory.
physical=$1
expected_source=$2
admission=$3
module=$4
shift 4
root=$(pwd -P)
host=$(hostname -s)
[[ "$(git rev-parse HEAD)" == "$expected_source" ]]
[[ -z "$(git status --porcelain --untracked-files=normal)" ]]

case "$host:$physical" in
    bumbershoot2:0) uuid=GPU-e2e1e952-fb87-773e-ce18-ef4b1fe0acb6 ;;
    bumbershoot2:1) uuid=GPU-78f61f97-3526-216d-f682-95adf299afe8 ;;
    bumbershoot1:3)
        [[ "$module" == bottle_scale_cvae ]]
        uuid=GPU-f7e4ab6a-cbae-86d5-300c-d0acd872e784
        ;;
    *) exit 2 ;;
esac
case "$module" in
    bottle_dynamics|bottle_dynamics_probe|bottle_direct|bottle_finetune|bottle_scale_fit|bottle_scale_score|bottle_scale_cvae|bottle_scale_cvae_score) ;;
    *) exit 2 ;;
esac

host_lock="/run/lock/cv-final-project-${uuid}.lock"
project_lock="$HOME/.local/share/cv_final_project/gpu-leases/${uuid}.lock"
exec 8<>"$host_lock" 9<>"$project_lock"
flock -n 8
flock -n 9
[[ "$(nvidia-smi -i "$physical" --query-gpu=uuid --format=csv,noheader)" == "$uuid" ]]
[[ -z "$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)" ]]
used=$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits)
[[ "$used" -le 100 ]]
mkdir "$admission"
printf '%s\n' "host=$(hostname -s)" "boot_id=$(cat /proc/sys/kernel/random/boot_id)" \
    "gpu_uuid=$uuid" "pid=$$" "pid_start_stat=$(cut -d ' ' -f 22 /proc/$$/stat)" \
    "host_lock=$host_lock" "project_lock=$project_lock" "source=$expected_source" \
    "stage=$module" "utc=$(date -u -Is)" "arguments=$*" > "$admission/started.txt"
sha256sum training/uv.lock >> "$admission/started.txt"
nvidia-smi -i "$uuid" --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader \
    >> "$admission/started.txt"

finish() {
    local code=$?
    printf '%s\n' "exit_code=$code" "utc=$(date -u -Is)" > "$admission/finished.txt"
    exit "$code"
}
trap finish EXIT
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONPATH="$root/src" PYTHONDONTWRITEBYTECODE=1
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-lightning-cu128"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export WANDB_DISABLE_CODE=true WANDB_CONSOLE=off
set -a
source "$HOME/cv_final_project/.env"
set +a
: "${WANDB_API_KEY:?missing project W&B credentials}"

uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
"$uv" run --project training --locked --no-sync python -u -m "cv_final_project.$module" "$@"
