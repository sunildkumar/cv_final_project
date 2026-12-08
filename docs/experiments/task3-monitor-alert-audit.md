# How quickly do the Task 3 monitors detect annotated breakdowns?

## Method

Use the [zero-shift monitor campaign](task3-monitor.md) and its frozen
scene split. Gemini reviewed complete timeout videos. Model inputs end at
each scored clip boundary. A timestamp means the first visible breakdown
that remained unrecovered according to Gemini. Its timing can depend on
hindsight. A prediction before the annotation may therefore indicate either
an early warning or a false alarm relative to the reference.

The independent audit joins by episode and checks scene, split, timing and
video hashes. It reconstructs active labels from raw seconds, separately
checks ceiling to the 20 Hz frame grid, and excludes terminal observations.
A null onset on a timeout removes that episode. Simulator successes remain
eligible negatives throughout. The clock control is reconstructed from
training-only smoothed frequencies at each elapsed cutoff.

Each model has its own threshold. Sort peak successful validation scores
ascending, discard the largest floor(N/20), then take the next float64 above
the highest remaining value. This handles tied scores at the 5% boundary.
Apply that exact threshold on held-out episodes. The test false-alarm rate can
exceed 5%.

- Detection delay starts at the raw Gemini timestamp and ends at the first
  score meeting threshold at or after onset. This includes sustained alerts.
- Strict delay counts a rollout as missed if it triggered any earlier alert.
- Both cumulative curves divide by every resolved timeout, including misses
  and episodes with no eligible post-onset clip.
- Mean capped delay assigns three seconds to misses and caps longer delays
  at three seconds. Detected-only medians condition on a successful detection.

## Engineering qualification

Bumbershoot1 GPUs 0–3 and Bumbershoot2 GPUs 0–1 ran all nine two-epoch
fits at 33b6567 with seed 2026. The smoke input SHA-256 was
`a52677669c0d354656e5b81be82b72d64b7cadb6091f58b2ac8ce43150cc5ddd`.
All 57 annotations belonged to training scenes. Four unresolved timeouts
were excluded. Every fifth represented scene in sorted order formed an
internal validation partition. Other successful attempts in represented
scenes were included. No official validation or test trajectories entered
these fits. W&B was disabled for this engineering check.

| Partition | Rollouts | Resolved timeouts | Eligible clips | Positive clips |
|---|---:|---:|---:|---:|
| Internal train | 174 | 41 | 3,303 | 920 |
| Internal validation | 45 | 12 | 865 | 275 |

All nine validation prediction files agreed with the reconstructed masks.
Every threshold and episode alert matched. Each model and the clock raised
one alarm among 33 successful validation rollouts. The clock eventually
flagged all twelve timed failures without a premature alert, illustrating
why detection delay matters. These tiny internal counts qualify the pipeline.

## Frozen production results

All nine GPU fits and CPU tests used revision `64cc299`, seed 2026 and
the same hosts as qualification. The campaign linked above and [PR #48](https://github.com/sunildkumar/cv_final_project/pull/48)
track training and W&B. We selected peak validation AP (first tie), stopping
after 12 unimproved epochs or 100 total. Labels SHA-256 was
`5b968373b4ec9ca08701ff96ef267f6a84c11525325ffe2feed3be28a85d002b`.
Excluding 40 unresolved timeouts left 671 train, 143 validation and 146
test episodes from disjoint scenes. The audit matched all validation and
test masks, thresholds, clock scores and alert events. Every resolved timeout
had at least one eligible clip after onset.

Test includes 2,910 clips (1,062 positive). All methods eventually exceeded
threshold after onset in all 46 resolved timeouts. The one-second count
allows earlier alerts. The early count reports how often the first alert
preceded onset, so the strict detection count equals 46 minus early.
Suffix 1 enables the auxiliary residual objective.

| Monitor | Within 1 s /46 | Early /46 | Successful episodes flagged /100 | Mean capped delay (s) |
|---|---:|---:|---:|---:|
| dino-mlp-0 | 23 | 14 | 4 | 1.328 |
| clock | 2 | 2 | 4 | 2.846 |
| vjepa-mlp-0 | 23 | 10 | 6 | 1.292 |
| vjepa-mlp-1 | 18 | 8 | 6 | 1.484 |
| vjepa-rnn-0 | 23 | 10 | 4 | 1.273 |
| vjepa-rnn-1 | 26 | 11 | 4 | 1.198 |
| vjepa-gru-0 | 30 | 17 | 4 | 0.993 |
| vjepa-gru-1 | 23 | 10 | 4 | 1.250 |
| vjepa-transformer-0 | 9 | 8 | 5 | 1.755 |
| vjepa-transformer-1 | 27 | 11 | 4 | 1.142 |

The clock catches up late. The plain GRU has the shortest capped delay but
also the most early alerts. A real system that stops on its first alarm
cannot count a second crossing as a timely rescue. Residual prediction
reduced delay for the Transformer and RNN but increased it for the GRU
and video MLP. These comparisons describe one seed, one task and provisional
full-video timestamps. The 46 timeouts share initial scenes, so they cannot
be treated as 46 independent scene draws. No intervention was tested.

Raw logs are `~/task3-monitor-{fit,test}-*.log` on Bumbershoot. Recreate
the three figures and machine-readable summary with the commands below.

## Reproduction

Use the shared Bumbershoot artifacts or copy the same directory layout locally.
Generate predictions using the linked campaign before running this audit.
Pilot logs are `~/task3-monitor-smoke-fit-*.log`. The analysis itself runs
on CPU, performs no training or threshold search on test, and uses the saved
scores at every eligible frame.

```sh
runs=~/cv-task3-monitor/outputs
manifest=~/cv-task3-cache/outputs/production/vjepa/manifest.jsonl
annotations=~/cv-task3-pilot/outputs/gemini326
uv run --locked python scripts/task3_monitor_analysis.py "$runs/monitor-smoke" "$manifest" "$annotations/smoke.jsonl" outputs/monitor-smoke-analysis --smoke
uv run --locked --with matplotlib==3.11.2 python scripts/task3_monitor_analysis.py "$runs/monitor" "$manifest" "$annotations/labels.jsonl" outputs/monitor-analysis
```

The first command writes the internal audit JSON. The second additionally
renders detection-delay, first-alert and monitor-operating-points in PNG and
PDF after verifying the frozen selection hashes.
