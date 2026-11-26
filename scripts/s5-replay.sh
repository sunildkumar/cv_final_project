#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  scripts/s5-replay.sh forecast --source-manifest SOURCE.json --cache-manifest CACHE.json \
    --selection SELECTION.json --selection-sha256 SHA256 --fit-root FIT_ROOT --test-root TEST_ROOT \
    --sample-id test/002019 --stride 1 --output FORECASTS.json --device cuda:0
  scripts/s5-replay.sh render [--cuda-env] --forecasts FORECASTS.json --output PLAYBACK.mp4 \
    [--hold-frames N]

Forecast uses the prepared encoder-cu128 environment. Acquire the GPU lease and
set CUDA_VISIBLE_DEVICES to the assigned GPU UUID before running it.
Render uses the prepared root encoder-cpu environment. Pass --cuda-env as the
first render option to reuse the prepared encoder-cu128 environment on the server.
Both commands honor UV_PROJECT_ENVIRONMENT and pass remaining arguments to Python.
EOF
}

if [[ $# == 0 || $1 == --help || $1 == -h ]]; then
    usage
    exit 0
fi

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
command=$1
shift
case "$command" in
    forecast)
        export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}
        exec uv run --project "$repo/encoder-cu128" --locked --offline --no-sync \
            python -m cv_final_project.synthetic_sliding_forecast "$@"
        ;;
    render)
        export CUDA_VISIBLE_DEVICES=''
        if [[ ${1:-} == --cuda-env ]]; then
            shift
            exec uv run --project "$repo/encoder-cu128" --locked --offline --no-sync \
                python -m cv_final_project.synthetic_sliding_playback "$@"
        fi
        exec uv run --project "$repo" --locked --offline --no-sync --extra encoder-cpu \
            python -m cv_final_project.synthetic_sliding_playback "$@"
        ;;
    *)
        printf 'Unknown command %s\n' "$command" >&2
        usage >&2
        exit 2
        ;;
esac
