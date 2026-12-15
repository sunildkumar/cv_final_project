#!/usr/bin/env bash
set -euo pipefail
gpu=$1
shift
exec 8>>"$HOME/.local/share/cv_final_project/gpu-leases/$gpu.lock"
exec 9>>"/run/lock/cv-final-project-$gpu.lock"
flock -n 8
flock -n 9
[[ -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" ]]
read -r mem util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ,)
((mem < 64 && util == 0))
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/src"
exec uv run --locked --no-sync --project encoder-cu128 python -u -m "${TOKEN_MODULE:-cv_final_project.task3_tokens}" "$@"
