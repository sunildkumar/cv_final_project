#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "$#" == 1 ]]
[[ "$(git rev-parse HEAD)" == "$1" && -z "$(git status --porcelain)" ]]
[[ "$(sha256sum training/uv.lock | cut -d' ' -f1)" == e551df019d89cb3c744a7c8fd061d56020af8f01283a7b6a5fe4c251652b3664 ]]
root="$PWD/outputs/future-events"
mkdir -p "$PWD/outputs"
mkdir "$root"
date -u -Is > "$root/start"
trap 'printf "exit=%s\nutc=%s\n" "$?" "$(date -u -Is)" > "$root/finish"' EXIT
set -a
source ~/cv_final_project/.env
set +a
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export WANDB_ENTITY=cv-final-project WANDB_DISABLE_CODE=true WANDB_CONSOLE=off
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-lightning-cu128"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
run() {
    "$uv" run --project training --locked --no-sync python -u -m cv_final_project.bottle_future_events "$@"
}
run ~/cv-bottle-stream-pilot/outputs/pilot ~/cv-bottle-raw-cache/outputs/v1/pooled \
    ~/cv-bottle-raw-cache/outputs/v1/plan.json ~/cv-bottle-fit-audit/outputs \
    ~/cv-bottle-physical-a7bf85/outputs/probes/validation.npz "$root/readouts"
run replay "$root/readouts" > "$root/replay.json"
