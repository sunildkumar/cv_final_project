#!/usr/bin/env bash
# Run once per GPU inside tmux, passing the physical UUID then collection flags.
set -euo pipefail
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec uv run --project server --locked --no-sync python -u -m cv_final_project.video.task3 collect --gpu "$@"
