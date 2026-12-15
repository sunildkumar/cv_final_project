#!/usr/bin/env bash
# Run only after the exact seal digest has been released.
set -euo pipefail
gpu=$1
seal=$2
approved=$3
out=$4
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
exec 9>"$HOME/.local/share/cv_final_project/gpu-leases/$uuid.lock"
flock -n 9 || exit 1
test -z "$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)"
export CUDA_VISIBLE_DEVICES=$uuid PYTHONPATH=$PWD/src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python=$HOME/cv-task3-token-training/training/.venv/bin/python
videos=$HOME/cv-task3-moderate/outputs/production
"$python" -m cv_final_project.state_release score "$seal" "$approved" "$videos" "$out"
"$python" scripts/state-release-check.py "$out" "$videos" "$seal"
