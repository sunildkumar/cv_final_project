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

### Original reset control

Run from e2a222b on Bumbershoot 1 CPU. Raw outputs live at
`~/cv-task3-moderate-training/outputs/original-reset`. The reset manifest
SHA-256 is 5d0a5c55bdca16d939d21de162f2bc287a5f5d91313a6b9cb3ce6afbbb34f6e8.
All other original inputs and missingness match the prior report.
A two-epoch engineering run used the historical smoke.jsonl with
`--monitor-smoke` and a separate output. It passed validation auditing
on 45 internal episodes and never scored test.

The [fit](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/8sr77t67)
reached validation AP 0.3941. Threshold 0.585508704185486 alarmed on
3/101 validation successes. On [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/xv5e2pws),
AP was 0.3910 across 2,910 windows (36.5% positive). AP through 9.55 s
was 0.1043. Mean AP across 31 matched times was 0.5532, close to the
clock's 0.5442 and below latest-frame DINO's 0.7811 and the original
validation-selected video GRU's 0.8111.

Three of 100 successes alarmed. Two of 46 timed failures alarmed, both
prematurely. The remaining 44 never alarmed. Thus no first alert identified
onset. Counting already-active alarms gives a misleading detected-only
median delay of 0.35 s. All scores tied within each held-out scene.
Four unresolved test timeouts were excluded.
