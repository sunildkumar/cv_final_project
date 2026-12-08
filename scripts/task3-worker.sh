#!/usr/bin/env bash
# Run once per GPU, e.g. inside tmux. Arguments after UUID go to task3 collect.
set -euo pipefail
gpu=${1:?provide the full GPU UUID}
shift
[[ "$gpu" =~ ^GPU-[[:xdigit:]-]+$ ]] || exit 2
leases="$HOME/.local/share/cv_final_project/gpu-leases"
mkdir -p "$leases"
exec 9>"$leases/$gpu.lock"
flock -n 9 || exit 3
used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
[[ "$used" =~ ^[0-9]+$ && "$used" -lt 100 ]] || exit 4
export CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec uv run --project server --locked --no-sync python -u -m cv_final_project.video.task3 collect "$@"
