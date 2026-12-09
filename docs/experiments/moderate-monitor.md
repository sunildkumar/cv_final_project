# Can the monitor recognize a breakdown beyond initial scene risk?

## Prespecified design

Compare a static DINOv2 reset-image MLP with latest-image DINOv2, eight
V-JEPA 2 heads and an elapsed-time lookup. A static score cannot localize
onset. Compare AP at matched times and distinguish premature alarms from
timely detections. Retain the original [monitor results](task3-monitor.md)
unchanged and fit only the new reset control there. Comparisons across
collections are descriptive. The original held-out results were already known.

Use the moderate collection's 200 scenes with five attempts each, split by
scene ID into 140 train, 30 validation and 30 test scenes. Follow the
[original protocol](task3-monitor.md) for every setting including zero shift,
active 16-frame cutoffs, seed 2026, balanced episode/class loss, auxiliary
targets, 100 epochs maximum, patience 12, first maximum validation AP and
the validation threshold targeting at most 5% successful-rollout alarms.
Seal all selections within each collection before scoring its test set.
Exclude unresolved timeouts and report missingness. Gemini timings are
provisional retrospective judgments. Include misses in deadline metrics.
Report all models and use validation AP for any headline selection.

Reset uses the same 384-wide two-layer MLP as latest-image DINO. Compute
one logit per episode and reuse it at all eligible times, including during
training. Moderate uses the raw reset image. The original control shares
the decoded first frame from attempt zero within each scene to avoid
attempt-specific compression artifacts. Image quality differs across cohorts.
The pooled early metric through frame 191 only includes active clips.
Check how many episodes remain at each time before assuming a common prefix.

## Reproduction

From this checkout on Bumbershoot, use a fresh output directory and W&B
credentials. Run the following shell function once per collection. Workers
may shard matrix calls with --only after the first plan exists.

```sh
uv sync --project training --locked --extra cu128
export OMP_NUM_THREADS=2
run() { uv run --project training --no-sync --env-file "$HOME/cv_final_project/.env" python "$@"; }
campaign() {
  out=$1 cache=$2 labels=$3 device=$4
  shift 4
  run scripts/task3_matrix.py fit --device "$device" --target monitor --output "$out" --cache "$cache" --labels "$labels" "$@"
  run scripts/task3_monitor_audit.py "$out" "$cache/vjepa/manifest.jsonl" "$labels" --freeze-selections
  run scripts/task3_matrix.py test --device cpu --target monitor --output "$out" --cache "$cache" --labels "$labels" "$@"
  run scripts/task3_monitor_audit.py "$out" "$cache/vjepa/manifest.jsonl" "$labels"
}
c=~/cv-task3-moderate-cache/outputs
campaign outputs/original-reset ~/cv-task3-cache/outputs/production ~/cv-task3-pilot/outputs/gemini326/labels.jsonl cpu --reset only --reset-manifest "$c/original/reset/manifest.jsonl"
campaign outputs/moderate "$c/production" ~/cv-task3-moderate/outputs/annotations/labels.jsonl gpu --reset include
```

## Results

Pending.
