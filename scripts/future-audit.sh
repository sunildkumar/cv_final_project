#!/usr/bin/env bash
set -euo pipefail
gpu=$1
fit=$2
out=$3
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
exec 9>"$HOME/.local/share/cv_final_project/gpu-leases/$uuid.lock"
flock -n 9 || exit 1
test -z "$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)"
export CUDA_VISIBLE_DEVICES=$uuid PYTHONPATH=$PWD/src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$HOME/cv-task3-token-training/training/.venv/bin/python" -u -m cv_final_project.future_audit "$fit" "$HOME/cv-task3-moderate/outputs/production" "$out"
