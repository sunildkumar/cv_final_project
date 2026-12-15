#!/usr/bin/env bash
# Run from a pinned Linux checkout, inside one dedicated tmux session per GPU.
set -euo pipefail
[[ $# == 5 ]] || exit 2
mode=$1
root=$2
source=$3
index=$4
uuid=$5
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" TORCH_COMPILE_DISABLE=1 PYTHONDONTWRITEBYTECODE=1
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/.local/share/cv_final_project/checkouts/libero-two-gpu.2MWM1b/server/.venv}"
exec "${CV_ROLLOUT_UV:-$HOME/.local/bin/uv}" run --project server --locked --no-sync python -u \
    scripts/bottle-scale3.py "$mode" "$root" "$source" --index "$index" --uuid "$uuid"
