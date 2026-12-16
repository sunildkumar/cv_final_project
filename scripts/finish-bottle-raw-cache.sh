#!/usr/bin/env bash
# Bounded wait for a known set of tmux workers, followed only by CPU checks and pooling.
set -euo pipefail
[[ $# == 5 ]] || exit 2
stage=$(realpath "$1")
digest=$2
worker_source=$3
workers=$4
audit_source=$5
cd "$(dirname "$0")/.."
[[ "$(git rev-parse HEAD)" == "$audit_source" && -z "$(git status --porcelain)" ]]
[[ "$workers" =~ ^[1-9][0-9]*$ ]]
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-encoder-parallel-cu128"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
run() { "$uv" run --project encoder-cu128 --locked --no-sync python -u "$@"; }
shopt -s nullglob
jobs=("$stage"/*-build.*/start)
[[ ${#jobs[@]} == "$workers" ]]
for i in {1..240}; do
    finished=("$stage"/*-build.*/finish)
    if (( ${#finished[@]} == workers )); then break; fi
    sleep 30
done
[[ ${#finished[@]} == "$workers" ]]
echo "Workers exited $(date -u -Is)"
run scripts/audit-bottle-raw-cache.py "$stage" "$digest" --source "$worker_source" --output "$stage/audit.json"
echo "Verified receipts and sampled reuse $(date -u -Is)"
run -m cv_final_project.video.bottle_raw_queue publish "$stage" "$digest"
echo "Verified every digest and published raw index $(date -u -Is)"
run -m cv_final_project.bottle_raw_derive --raw-index "$stage/index.json" \
    --raw-index-sha256 "$(sha256sum "$stage/index.json" | cut -d' ' -f1)" \
    --output "$stage/pooled" --workers 8
echo "Verified and derived pooled features $(date -u -Is)"
