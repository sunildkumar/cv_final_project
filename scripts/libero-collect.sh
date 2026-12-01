#!/usr/bin/env bash
# Run only on Sunil's host after the pilot and an exclusive GPU allocation.
set -euo pipefail
if [[ $# -ne 2 ]]; then
  echo "usage: scripts/libero-collect.sh PLAN_JSON COLLECTION_OUTPUT" >&2
  exit 2
fi
plan_path=$1
collection_output=$2
: "${CUDA_VISIBLE_DEVICES:?Set this to exactly one leased physical GPU UUID}"
mkdir -p "$collection_output/logs"
task_ids=$(uv run --project server --locked --no-sync python - "$plan_path" <<'PY'
import sys
from cv_final_project.video.collection import CollectionPlan
print(' '.join(str(i) for i in CollectionPlan.read(sys.argv[1]).task_ids))
PY
)
for task_id in $task_ids; do
  resume_args=()
  if [[ -d "$collection_output/task-$(printf '%02d' "$task_id")" ]]; then
    resume_args=(--resume)
  fi
  # Each task has a finite attempt and step budget. A nonzero exit halts expansion.
  uv run --project server --locked --no-sync python -m cv_final_project.video.collection collect \
    --plan "$plan_path" --output "$collection_output" --task-id "$task_id" "${resume_args[@]}" \
    > "$collection_output/logs/task-$task_id-$(date -u +%Y%m%dT%H%M%SZ).log" 2>&1
done
