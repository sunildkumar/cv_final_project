#!/usr/bin/env bash
# Run inside tmux on an explicitly allocated GPU. Credentials come from env.
set -euo pipefail
if [[ $# -ne 3 ]]; then
  echo 'usage: scripts/libero-grouped.sh gate|fit|test RELEASE_ROOT RUN_ROOT' >&2
  exit 2
fi
phase=$1
release_root=$2
run_root=$3
case "$phase" in
  gate|fit|test) ;;
  *) echo "unknown phase: $phase" >&2; exit 2 ;;
esac
protocol=configs/libero-grouped-v1.json
if [[ ! ${CUDA_VISIBLE_DEVICES:-} =~ ^GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ]]; then
  echo 'Set CUDA_VISIBLE_DEVICES to exactly one leased physical GPU UUID.' >&2
  exit 2
fi
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export WANDB_ENTITY=cv-final-project
export WANDB_PROJECT=libero-forecasting
export WANDB_BASE_URL=https://api.wandb.ai
# Check the same CUDA runtime used by encoding before staging or producing caches.
if [[ "$phase" == gate || "$phase" == fit ]]; then
  uv run --project encoder-cu128 --locked python - <<'PY_GPU'
import torch

if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit("The encoder runtime must see exactly one available CUDA GPU.")
PY_GPU
fi
mkdir -p "$run_root"

encode_split() {
  local stage_path=$1 split=$2 cache_output=$3
  if [[ ! -f "$cache_output/manifest.json" ]]; then
    uv run --project encoder-cu128 --locked python -m cv_final_project.video encode \
      --manifest "$stage_path/episodes.json" --config configs/video/libero-vjepa.json \
      --split "$split" --device cuda --clip-batch-size 1 --max-windows 1000000 \
      --output "$cache_output"
  fi
}

case "$phase" in
gate)
  uv run --locked python -m cv_final_project.libero_protocol stage \
    --release "$release_root" --protocol "$protocol" --gate --output "$run_root/gate-stage"
  encode_split "$run_root/gate-stage" train "$run_root/gate-cache"
  uv run --locked python -m cv_final_project.libero_protocol bind \
    --stage "$run_root/gate-stage" --cache-manifests "$run_root/gate-cache/manifest.json" --output "$run_root/gate-bound"
  uv run --project training --locked --extra cu128 python -m cv_final_project.libero_train single-video \
    --bundle "$run_root/gate-bound/bundle.json" --output "$run_root/single-video" --device cuda:0 --tracking online
  ;;
fit)
  uv run --locked python - "$run_root/single-video/report.json" "$protocol" <<'PY'
import sys, subprocess
from cv_final_project.libero_protocol import MODELS, read_json
from cv_final_project.video.collection import digest
gate = read_json(sys.argv[1])
if (not gate['passed'] or gate['protocol_sha256'] != digest(sys.argv[2])
        or {r['model'] for r in gate['results']} != set(MODELS)
        or not all(r['passed'] and r['exact_reload'] for r in gate['results'])
        or gate['identity']['git_commit'] != subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()):
    raise RuntimeError('Do not scale: single-video gate failed or code/protocol changed')
PY
  if [[ ! -f "$run_root/full-bound/bundle.json" ]]; then
    if [[ ! -d "$run_root/full-stage" ]]; then
      uv run --locked python -m cv_final_project.libero_protocol stage \
        --release "$release_root" --protocol "$protocol" --output "$run_root/full-stage"
    fi
    for split in train validation test; do
      encode_split "$run_root/full-stage" "$split" "$run_root/cache-$split"
    done
    uv run --locked python -m cv_final_project.libero_protocol bind \
      --stage "$run_root/full-stage" --cache-manifests "$run_root/cache-train/manifest.json" \
      "$run_root/cache-validation/manifest.json" "$run_root/cache-test/manifest.json" --output "$run_root/full-bound"
  fi
  uv run --project training --locked --extra cu128 python -m cv_final_project.libero_train fit-all \
    --bundle "$run_root/full-bound/bundle.json" --gate-report "$run_root/single-video/report.json" \
    --output "$run_root/fits" --device cuda:0 --tracking online --resume
  ;;
test)
  uv run --project training --locked --extra cu128 python -m cv_final_project.libero_train test \
    --bundle "$run_root/full-bound/bundle.json" --selection "$run_root/fits/selection.json" \
    --output "$run_root/test" --device cuda:0 --tracking online
  ;;
esac
