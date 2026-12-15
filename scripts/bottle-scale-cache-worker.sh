#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 6 || $# -gt 7 ]]; then
    echo 'Usage: bottle-scale-cache-worker.sh ROLE PRODUCER STAGE GPU SOURCE PART_COUNT [SELECTION_FREEZE]' >&2
    exit 2
fi
role=$1
producer=$(realpath "$2")
stage=$(realpath "$3")
gpu=$4
source=$5
total=$6
root=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$root"
[[ "$(git rev-parse HEAD)" == "$source" && -z "$(git status --porcelain --untracked-files=normal)" ]]

case "$role:$#" in
    development:6) split=train ;;
    test:7)
        split=test
        selection=$(realpath "$7")
        sha256sum -c "$selection"
        ;;
    *) exit 2 ;;
esac
[[ "$total" =~ ^[1-9][0-9]*$ ]]

export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-encoder-parallel-cu128"
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$root/src" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
cache_cli() {
    "$uv" run --project "$root/encoder-cu128" --locked --no-sync python \
        -m cv_final_project.video.bottle_scale_cache "$@"
}

mkdir -p "$stage/$role"
shopt -s nullglob
while :; do
    finished=("$stage/$role"/worker-*/part-*/seal.json)
    if (( ${#finished[@]} >= total )); then
        [[ ${#finished[@]} -eq "$total" ]]
        exit
    fi
    for seal in "$producer/$split"/worker-*/part-*/seal.json; do
        chunk=${seal%/seal.json}
        name=${chunk#"$producer/$split/"}
        part="$stage/$role/$name"
        mkdir -p "$(dirname "$part")"
        if ! mkdir "$part" 2>/dev/null; then
            continue
        fi
        printf 'Claimed %s on %s GPU %s at %s\n' "$name" "$(hostname -s)" "$gpu" "$(date -u -Is)"
        (
            if [[ "$role" == test ]]; then
                install -m 0444 "$selection" "$part/selection-freeze.sha256"
            fi
            cache_cli plan "$chunk" --role "$role" --output "$part/plan.json"
            chmod 0444 "$part/plan.json"
            if python3 -c 'import json, sys; exit(not json.load(open(sys.argv[1]))["episodes"])' "$part/plan.json"; then
                bash "$root/scripts/bottle-dynamics-cache.sh" "$role" "$part/plan.json" "$chunk" "$part" 0 "$gpu" "$source"
            fi
            cache_cli audit "$chunk" "$part" --role "$role" --output "$part/seal.json"
            chmod 0444 "$part/seal.json"
        ) > "$part/worker.log" 2>&1
    done
    sleep 15
done
