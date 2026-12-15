#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 7 ]]; then
    echo 'Usage: bottle-dynamics-cache.sh ROLE PLAN FOOTAGE STAGE SHARD GPU_INDEX SOURCE_SHA' >&2
    exit 2
fi
role=$1
plan=$(realpath "$2")
footage=$(realpath "$3")
stage=$(realpath "$4")
shard=$5
index=$6
source=$7
root=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$root"
[[ "$role" == development || "$role" == test ]]
[[ "$shard" =~ ^[0-3]$ && "$index" =~ ^[0-3]$ ]]
host=$(hostname -s)
[[ "$(git rev-parse HEAD)" == "$source" ]]
[[ -z "$(git status --porcelain --untracked-files=normal)" ]]
case "$host:$index" in
    bumbershoot1:0) uuid=GPU-9d7d0333-b823-a27a-69fc-70ce1a017cb4 ;;
    bumbershoot1:1) uuid=GPU-d6f4515f-7164-b3ca-620a-ac9b718e9219 ;;
    bumbershoot1:2) uuid=GPU-f5853a3d-11f2-4eb8-a689-e62bc471e8dc ;;
    bumbershoot1:3) uuid=GPU-f7e4ab6a-cbae-86d5-300c-d0acd872e784 ;;
    bumbershoot2:0) uuid=GPU-e2e1e952-fb87-773e-ce18-ef4b1fe0acb6 ;;
    bumbershoot2:1) uuid=GPU-78f61f97-3526-216d-f682-95adf299afe8 ;;
    *) exit 2 ;;
esac
[[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["role"])' "$plan")" == "$role" ]]
if [[ "$role" == test ]]; then
    sha256sum -c "$stage/selection-freeze.sha256"
fi
label=$(printf 'shard-%02d' "$shard")
admission="$stage/$label.admission.txt"
finished="$stage/$label.finished.txt"
[[ ! -e "$stage/$label" && ! -e "$admission" && ! -e "$finished" ]]
host_lock=/run/lock/cv-final-project-${uuid}.lock
project_lock="$HOME/.local/share/cv_final_project/gpu-leases/${uuid}.lock"
[[ -f "$host_lock" && -f "$project_lock" ]]
exec 8<>"$host_lock" 9<>"$project_lock"
flock -n 8
flock -n 9
[[ "$(nvidia-smi -i "$index" --query-gpu=uuid --format=csv,noheader)" == "$uuid" ]]
[[ -z "$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)" ]]
used=$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits)
[[ "$used" -le 100 ]]
(
    set -o noclobber
    printf '%s\n' "role=$role" "host=$(hostname -s)" "boot_id=$(cat /proc/sys/kernel/random/boot_id)" \
        "gpu_uuid=$uuid" "gpu_index=$index" "pid=$$" "pid_start_stat=$(cut -d ' ' -f 22 /proc/$$/stat)" \
        "host_lock=$host_lock" "project_lock=$project_lock" "source=$source" "utc=$(date -u -Is)" \
        "plan=$plan" "footage=$footage" "stage=$stage" "shard=$shard" "batch_size=4" > "$admission"
)
sha256sum "$plan" "$root/encoder-cu128/uv.lock" \
    "$root/src/cv_final_project/video/"{bottle_dynamics_cache,bottle_oracle_cache,encoder,folder_cache}.py >> "$admission"
nvidia-smi -i "$uuid" --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader >> "$admission"
finish() {
    rc=$?
    printf '%s\n' "exit_code=$rc" "utc=$(date -u -Is)" > "$finished"
    exit "$rc"
}
trap finish EXIT
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONPATH="$root/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-encoder-parallel-cu128"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
"$uv" run --project "$root/encoder-cu128" --locked --no-sync python -u -m cv_final_project.video.bottle_dynamics_cache \
    encode "$plan" "$footage" "$stage/$label" --shard "$shard" --batch-size 4
