# LIBERO grouped split and label-budget audit

## Question and scope

Can the published LIBERO trajectories be partitioned near 70/15/15 within each
eligible task without splitting repeated benchmark initial states, while
retaining positive/negative forecasting windows in each task and split?

This report records a completed **metadata/split audit**, not an encoder,
single-video pretrained-feature fit, full training comparison, or model-quality
result. The downstream GPU execution protocol is in
[the grouped forecasting handoff](../libero-grouped-forecasting.md).

## Inputs, method and controls

- Dataset: `sunildkumar/libero-event-forecasting`, immutable Hub revision
  `f631bbda6c1bb940ee6b9a8572b84187d87a8f64`.
- Release scope: `addbcfd8e7f7ab47a1c435f52e317a80dcc43aa459875454f2c619390fac9efd`.
- Source episode manifest SHA-256:
  `eebf104253f4ed12f8c5c7bdfeee9123bce662ecc0080028db2e336c9032ef49`.
- Published inventory SHA-256:
  `3fcaa7710bd9cc7463c30f2f0ec3bc641b5e367b678e9ec09d32d4904dada476`.
- Frozen protocol SHA-256:
  `8d8efc8f80d34932a6618e019cb7212b3a2e8b1ec7f403e1939ed11d04b51fa7`.
- Original collection seed 2026, natural policy outcomes only. Task 4 excluded
  downstream, with the original publication untouched.
- Group by task ID and benchmark initial-state index. Fifty groups per task;
  do not randomly split windows or repeated-initial-state trajectories.
- Use seed 2026 and 512 candidate hash-ordered group partitions per task.
  Minimize the predeclared relative count imbalance objective for videos,
  successful videos, positive windows and negative windows. Require both event
  classes in each eligible task/split. Round group counts by largest remainder,
  alternating validation/test tie priority across sorted tasks.
- Event horizon 3 seconds, clips from `configs/video/libero-vjepa.json`, source
  timestamp/frame geometry and simulator success flags. Post-success cutoffs
  and short negative tails are masked. No learned features or model scores
  enter assignment or budget construction.

## Observed split inventory

| Split | Videos | Initial-state groups | Success videos | Timeout videos | Positive windows | Negative windows | Censored windows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 647 | 315 | 246 | 401 | 924 | 11,624 | 1,625 |
| Validation | 137 | 68 | 52 | 85 | 199 | 2,477 | 342 |
| Test | 139 | 67 | 52 | 87 | 201 | 2,507 | 350 |
| Excluded task 4 | 150 | 50 | 19 | 131 | 71 | 3,264 | 526 |

There are 450 eligible initial-state groups and 923 eligible videos. Train,
validation and test have disjoint group identities and cover every eligible
episode exactly once. All nine tasks are represented in every experimental
split. Eligible source video hashes are all unique (923 distinct hashes), with
zero exact byte-hash overlaps across splits. This check uses the published
checksum metadata; local video payloads were not downloaded or re-decoded.

## Observed nested training-label inventories

Budgets select nested whole training-group prefixes within each task. Each
prefix includes positive/negative support using training labels only; remaining
ordering is seeded. This is a stratified label-availability benchmark.

| Nominal budget | Groups | Videos with labels | Positive windows | Negative windows | Supervised windows |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10% | 36 | 72 | 111 | 1,257 | 1,368 |
| 25% | 81 | 163 | 250 | 2,846 | 3,096 |
| 100% | 315 | 647 | 924 | 11,624 | 12,548 |

Rounding changes the realized fractions. Auxiliary training may use every
training group's valid future embeddings; validation/test remain outside all
training losses. Event masks and future-clip masks are distinct.

The frozen single-video gate uses training episode
`libero_10/task-00/attempt-0006`, 372 frames at 20 Hz, first success at frame
371 and 19 complete observed windows. It was selected before fitting using
training membership and availability of both event classes.

## Reproduce

On December 1, 2026, macOS arm64, Python 3.12.14. Download the small metadata,
source manifest and sealed inventory at the pinned Hub revision, preserving
their relative paths. The local snapshot is ignored at
`datasets/libero-forecasting-metadata/releases/addbcfd8e7f7ab47a1c435f52e317a80dcc43aa459875454f2c619390fac9efd`.

```sh
uv run --locked python -m cv_final_project.libero_protocol freeze \
  --release datasets/libero-forecasting-metadata/releases/addbcfd8e7f7ab47a1c435f52e317a80dcc43aa459875454f2c619390fac9efd \
  --output outputs/reproduced-libero-grouped.json
cmp configs/libero-grouped-v1.json outputs/reproduced-libero-grouped.json
```

The checked-in protocol stores exact episode membership, group/budget ordering,
source identities, encoder/model settings and training rules. The implementation
revision is `4ba02824fe29b8e1203d8e5eb350b4fa35879a55`, published in
[PR #36](https://github.com/sunildkumar/cv_final_project/pull/36). Use the reviewed
PR head for execution and record its full Git SHA in every run; this follow-up
only adds publication references to the original implementation.

## Failures and limitations

The first freeze attempt failed because adding Python Counters removes zero
entries; a group with no positive windows then lacked a `positive` key. Group
counts now retain explicit zero values. Final deterministic generation and CPU
checks passed after this correction. Validation/test rounding was balanced
across tasks before freezing; no model had been fit or evaluated.

These are counts inferred from recorded flags/timestamps, not manually reviewed
event annotations or successful pretrained training. Initial-state grouping and
byte-hash checks do not prove absence of all semantic near-duplicates. Collection
stopping rules affect prevalence. Labels describe task completion within a
horizon, and the benchmark masks are outcome-stratified rather than naturally
missing annotations. Every task is familiar to the training head; this split
does not measure held-out-task transfer. Real pretrained-feature overfitting,
twelve-fit results, W&B curves, baselines and test scores are still pending on
Sunil's GPU server. No W&B training run was started during the metadata audit.
