#!/usr/bin/env bash
# Guard one benchmark or disjoint shard with the existing floodcity GPU lease.
set -euo pipefail

fail() { printf 'parallel cache worker: %s\n' "$*" >&2; exit 1; }
[[ $# -ge 8 ]] || fail 'usage: cache_parallel_worker.sh benchmark|shard GPU_INDEX GPU_UUID EXPECTED_COMMIT EXPECTED_SOURCE_SHA256 TIMEOUT_SECONDS SOURCE_MANIFEST FRESH_OUTPUT [MODE_ARGS...]'
mode=$1 index=$2 uuid=$3 commit=$4 source_sha=$5 budget=$6 source=$7 output=$8
shift 8
[[ $mode == benchmark || $mode == shard ]] || fail 'expected benchmark or shard'
[[ $index == 0 || $index == 2 ]] || fail 'only physical GPUs 0 and 2 are in this workflow'
[[ $uuid =~ ^GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ]] || fail 'expected physical GPU UUID'
[[ $commit =~ ^[0-9a-f]{40}$ && $source_sha =~ ^[0-9a-f]{64}$ ]] || fail 'expected pinned Git and source hashes'
[[ $budget =~ ^[1-9][0-9]*$ ]] || fail 'timeout must be positive integer seconds'
[[ $(hostname -s) == floodcity ]] || fail 'worker is restricted to floodcity'
[[ -n ${UV_PROJECT_ENVIRONMENT:-} && -x $UV_PROJECT_ENVIRONMENT/bin/python ]] || fail 'set prepared encoder UV_PROJECT_ENVIRONMENT'
[[ $(git rev-parse --show-toplevel) == "$PWD" && $(git rev-parse HEAD) == "$commit" ]] || fail 'checkout differs from reviewed revision'
[[ -z $(git status --porcelain) ]] || fail 'checkout must be clean'
source=$(realpath -e -- "$source")
output=$(realpath -m -- "$output")
[[ -f $source && ! -e $output && ! -e $output.launcher && -d $(dirname -- "$output") ]] || fail 'expected a source manifest and fresh output under an existing parent'
source_dir=$(dirname -- "$source")
[[ $output != "$source_dir" && $output != "$source_dir/"* ]] || fail 'output must be outside the source dataset'
printf '%s  %s\n' "$source_sha" "$source" | sha256sum --check --status || fail 'source manifest differs from reviewed bytes'

lock="/run/lock/cv-final-project-${uuid}.lock"
exec 9>>"$lock"
flock --nonblock 9 || fail "GPU reservation is held: $uuid"
device=$(nvidia-smi -i "$uuid" --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
IFS=, read -r actual_index actual_uuid memory_used utilization <<<"${device//[[:space:]]/}"
[[ $actual_index == "$index" && $actual_uuid == "$uuid" ]] || fail 'physical GPU identity differs from review'
apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits)
if awk -F, -v gpu="$uuid" '{gsub(/^[[:space:]]+|[[:space:]]+$/, "", $1)} $1 == gpu {found=1} END {exit !found}' <<<"$apps"; then
    fail 'assigned GPU already has a compute process'
fi
[[ $memory_used =~ ^[0-9]+$ && $utilization =~ ^[0-9]+$ ]] || fail 'GPU occupancy readings unavailable'
(( memory_used <= 64 && utilization == 0 )) || fail 'GPU shows residual allocation or activity'

mkdir -- "$output.launcher"
exec > >(tee "$output.launcher/launcher.log") 2>&1
trap 'printf "parallel cache worker failed at line %s (exit %s)\n" "$LINENO" "$?" >&2' ERR
export CUDA_VISIBLE_DEVICES="$uuid" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CV_CACHE_SOURCE_COMMIT="$commit" CV_CACHE_GPU_UUID="$uuid" CV_CACHE_GPU_INDEX="$index"
export CV_CACHE_BOOT_ID="$(cat /proc/sys/kernel/random/boot_id)" CV_CACHE_HOST="$(hostname)"
export CV_CACHE_NVIDIA_DRIVER="$(nvidia-smi -i "$uuid" --query-gpu=driver_version --format=csv,noheader)"
export CV_CACHE_UV="$(uv --version)"
printf '%s\n' "mode=$mode" "commit=$commit" "source_manifest_sha256=$source_sha" "boot_id=$CV_CACHE_BOOT_ID" \
    "host=$CV_CACHE_HOST" "gpu_index=$index" "gpu_uuid=$uuid" "driver=$CV_CACHE_NVIDIA_DRIVER" \
    "uv=$CV_CACHE_UV" "launcher_pid=$$" "launcher_start_ticks=$(awk '{print $22}' "/proc/$$/stat")" \
    "lock=$lock" "timeout_seconds=$budget" "started_utc=$(date -u +%FT%TZ)" > "$output.launcher/admission.txt"

runtime=(uv run --project encoder-cu128 --locked --offline --no-sync python)
if [[ $mode == benchmark ]]; then
    command=("${runtime[@]}" -m cv_final_project.synthetic_cache_batch_benchmark "$source" "$output")
else
    command=("${runtime[@]}" -m cv_final_project.synthetic_cache_parallel shard "$source" "$output" --device cuda:0
             --expected-source-sha256 "$source_sha")
fi
timeout --kill-after=30s "${budget}s" "${command[@]}" "$@"
date -u +%FT%TZ > "$output.launcher/complete.txt"
