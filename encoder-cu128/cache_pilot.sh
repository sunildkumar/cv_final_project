#!/usr/bin/env bash
# Run from the reviewed checkout with the encoder runtime already synced.
set -euo pipefail

fail() { printf 'pilot cache: %s\n' "$*" >&2; exit 1; }
usage='usage: cache_pilot.sh benchmark|full GPU_UUID SOURCE_MANIFEST EMPTY_OUTPUT_DIR QUALIFICATION_JSON [BENCHMARK_JSON]'
[[ $# == 5 || $# == 6 ]] || fail "$usage"
mode=$1
[[ $mode == benchmark && $# == 5 || $mode == full && $# == 6 ]] || fail "$usage"
gpu_uuid=$2
[[ $gpu_uuid =~ ^GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ]] || fail 'expected a physical GPU UUID'
[[ $(hostname -s) == floodcity ]] || fail 'this launch path is restricted to floodcity'
[[ -n ${UV_PROJECT_ENVIRONMENT:-} && -x $UV_PROJECT_ENVIRONMENT/bin/python ]] || fail 'set UV_PROJECT_ENVIRONMENT to the prepared encoder venv'
[[ -f $3 && -d $4 && -f $5 ]] || fail 'source manifest, output directory, and qualification report must exist'
output=$(realpath -e -- "$4")
source=$(realpath -e -- "$3")
source_directory=$(dirname -- "$source")
[[ $output != "$source_directory" && $output != "$source_directory/"* ]] || fail 'output must be outside the source dataset'
[[ -z $(find "$output" -mindepth 1 -maxdepth 1 -print -quit) ]] || fail 'output directory must be empty'
[[ $(git rev-parse --show-toplevel) == "$PWD" && -f encoder-cu128/uv.lock ]] || fail 'run from the repository root'
[[ -z $(git status --porcelain) ]] || fail 'checkout must be clean'

exec > >(tee "$output/launcher.log") 2>&1
trap 'printf "pilot cache: launcher failed at line %s (exit %s)\n" "$LINENO" "$?" >&2' ERR

# Same host-local lock and occupancy criteria as the earlier qualification.
lock="/run/lock/cv-final-project-${gpu_uuid}.lock"
exec 9>>"$lock"
flock --nonblock 9 || fail "GPU reservation is held: $gpu_uuid"
device=$(nvidia-smi -i "$gpu_uuid" --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
IFS=, read -r index actual_uuid memory_used utilization <<<"${device//[[:space:]]/}"
[[ $index == 0 && $actual_uuid == "$gpu_uuid" ]] || fail 'approved UUID is not qualified physical GPU 0'
apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits)
if awk -F, -v gpu="$gpu_uuid" '$1 == gpu {found=1} END {exit !found}' <<<"$apps"; then
    fail 'approved GPU already has compute processes'
fi
[[ $memory_used =~ ^[0-9]+$ && $utilization =~ ^[0-9]+$ ]] || fail 'GPU occupancy readings unavailable'
(( memory_used <= 64 && utilization == 0 )) || fail 'approved GPU shows residual memory use or activity'

CUDA_VISIBLE_DEVICES=$gpu_uuid
CV_CACHE_SOURCE_COMMIT=$(git rev-parse HEAD)
CV_CACHE_BOOT_ID=$(cat /proc/sys/kernel/random/boot_id)
CV_CACHE_HOST=$(hostname)
CV_CACHE_GPU_UUID=$gpu_uuid
CV_CACHE_NVIDIA_DRIVER=$(nvidia-smi -i "$gpu_uuid" --query-gpu=driver_version --format=csv,noheader)
CV_CACHE_UV=$(uv --version)
export CUDA_VISIBLE_DEVICES CV_CACHE_SOURCE_COMMIT CV_CACHE_BOOT_ID CV_CACHE_HOST
export CV_CACHE_GPU_UUID CV_CACHE_NVIDIA_DRIVER CV_CACHE_UV
printf '%s\n' "commit=$CV_CACHE_SOURCE_COMMIT" "boot_id=$CV_CACHE_BOOT_ID" "host=$CV_CACHE_HOST" \
    "gpu_uuid=$gpu_uuid" "driver=$CV_CACHE_NVIDIA_DRIVER" "uv=$CV_CACHE_UV" \
    "launcher_pid=$$" "lock=$lock" "memory_used_mib=$memory_used" \
    "utilization_percent=$utilization" >"$output/admission.txt"

arguments=("$mode" "$source" "$output" "$5")
if [[ $mode == full ]]; then
    arguments+=("$6")
fi
uv run --project encoder-cu128 --locked --no-sync python \
    -m cv_final_project.synthetic_cache_pilot "${arguments[@]}"
printf 'pilot cache: worker exited successfully on %s\n' "$gpu_uuid"
