#!/usr/bin/env bash
# Run one finite GPU queue or a CPU-only shard sealer in a dedicated tmux session.
set -euo pipefail
mode=$1
split=$2
worker=$3
root=$4
source_revision=$5
original="$HOME/cv-bottle-data/outputs"
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
export TORCH_COMPILE_DISABLE=1
export HF_HUB_OFFLINE=1
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/checkouts/libero-two-gpu.2MWM1b/server/.venv"
runner=("$HOME/.local/bin/uv" run --project server --locked --no-sync python -u scripts/bottle-scale.py)
args=("$split" "$worker" --root "$root" --original "$original" --source "$source_revision")
shard="$root/$split/worker-$worker"
mkdir -p "$shard"
if [[ "$mode" == collect ]]; then
    code=0
    "${runner[@]}" collect "${args[@]}" || code=$?
    printf '%s\n' "$code" > "$shard/collect.exit.tmp"
    mv "$shard/collect.exit.tmp" "$shard/collect.exit"
    exit "$code"
fi
if [[ "$mode" != seal ]]; then
    exit 2
fi
# A CPU-only process follows ordered GPU output and seals as soon as all
# five attempts from every scene in each part have been atomically committed.
"$UV_PROJECT_ENVIRONMENT/bin/python" - "$split" "$worker" <<'PY' |
import json
import sys

split, worker = sys.argv[1], int(sys.argv[2])
with open("docs/experiments/goal2-bottle-scale-plan.json") as stream:
    start, end, workers, width = json.load(stream)["allocation"][split]
scenes = list(range(start + workers.index(worker), end, len(workers)))
for i in range(0, len(scenes), width):
    print(i // width, *scenes[i:i + width])
PY
while read -r part scene_ids; do
    part_dir=$(printf '%s/part-%02d' "$shard" "$part")
    if [[ -f "$part_dir/seal.json" ]]; then
        continue
    fi
    for scene in $scene_ids; do
        last_attempt=$(printf '%s/scene-%04d/attempt-4/receipt.json' "$shard" "$scene")
        while [[ ! -f "$last_attempt" ]]; do
            if [[ -f "$shard/collect.exit" ]]; then
                printf 'Collection exited without %s\n' "$last_attempt" >&2
                exit 1
            fi
            sleep 5
        done
    done
    "${runner[@]}" seal "${args[@]}" --part "$part"
done
