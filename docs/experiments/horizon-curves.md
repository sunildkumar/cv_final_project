# How does breakdown ranking change with forecast horizon?

Use the [frozen forecasting protocol](task3-horizons.md). This analysis
compares pooled average precision (AP) across all eligible observations
and across the subset still before onset, including successful episodes.
Only the latter isolates advance warning. At zero horizon it contains no
positives, so its AP is undefined. Both the eligible observations and
positive prevalence change with horizon. A rising curve alone cannot
establish improved anticipation. Read alongside the separate matched
support analysis.

## Paired comparisons

Before inspecting fits we specified latest image minus clock, video MLP
minus latest image, stateful heads minus the corresponding video MLP, and
each auxiliary variant minus its own classification-only counterpart.
Each comparison uses the same test observations at that horizon. All AP
calculations group tied scores. Threshold-based alerts are reported in
the training campaign separately.

Resample held-out initial scenes with replacement 2,000 times, retaining
all their observations with the sampled multiplicity. Use the same draws
for models and horizons within each collection (NumPy seed 2026).
Recompute AP in each draw before differencing. Report percentile intervals
and valid draw counts, excluding replicates without positives. These
exploratory intervals describe scene variation conditional on a single
training seed, the observed annotations and the fitted models. They are
unadjusted for multiple comparisons. Prior experiments used these test
scenes. No new independent generalization claim is warranted.

## Execution and reproduction

Bumbershoot1 GPUs 0–3 and Bumbershoot2 GPUs 0–1 ran the fits in leased
tmux sessions from `~/cv-task3-horizons` at `a19cc6c`. Logs are in
`outputs/logs`. Each dataset and horizon gets an independent validation
audit and selection seal before CPU scoring. Refer to the linked protocol
for model settings, stopping and fit reproduction. From the analysis branch
run the following using the shared output directory or an equivalent copy.

```sh
runs=~/cv-task3-horizons/outputs
plot() { uv run --locked --with matplotlib==3.11.2 python -m cv_final_project.horizon_curves "$@"; }
plot "$runs/original" ~/cv-task3-pilot/outputs/gemini326/labels.jsonl outputs/horizons/original
plot "$runs/moderate" ~/cv-task3-moderate/outputs/annotations/labels.jsonl outputs/horizons/moderate
```

Append `--frames 64` for the first 3.2-second comparison. Summary JSON
contains point estimates, support counts, model intervals and paired
differences. Classification and auxiliary figures share static controls.
The effects figure uses percentage points. The matching JSON stores fractions.
## Held-out results

For each cohort and horizon, select the model with highest overall
validation AP. Keep this choice fixed for both test metrics. The selected
figure compares this model with the latest image, elapsed time and positive
share. Model identity can change across horizons. Suffix 1 denotes auxiliary
prediction. At zero horizon there are no pre-onset positives.

### Original

| Seconds | Scope | Positive / eligible | Validation choice | Selected AP [95% interval] | Latest AP | Clock AP |
|---:|---|---:|---|---:|---:|---:|
| 0 | overall | 1062 / 2910 | vjepa-gru-0 | 0.979 [0.961, 0.992] | 0.967 | 0.878 |
| 0.8 | overall | 1061 / 2774 | vjepa-gru-0 | 0.976 [0.952, 0.990] | 0.963 | 0.875 |
| 0.8 | pre | 45 / 1758 | vjepa-gru-0 | 0.188 [0.118, 0.388] | 0.132 | 0.044 |
| 1.6 | overall | 1060 / 2628 | vjepa-transformer-1 | 0.971 [0.946, 0.985] | 0.957 | 0.875 |
| 1.6 | pre | 90 / 1658 | vjepa-transformer-1 | 0.344 [0.226, 0.478] | 0.193 | 0.090 |
| 2.4 | overall | 1058 / 2482 | vjepa-rnn-1 | 0.970 [0.949, 0.983] | 0.960 | 0.876 |
| 2.4 | pre | 134 / 1558 | vjepa-rnn-1 | 0.457 [0.329, 0.585] | 0.312 | 0.138 |
| 3.2 | overall | 1056 / 2336 | vjepa-rnn-1 | 0.966 [0.944, 0.980] | 0.953 | 0.877 |
| 3.2 | pre | 178 / 1458 | vjepa-rnn-1 | 0.483 [0.332, 0.639] | 0.390 | 0.190 |
| 4.8 | overall | 1043 / 2044 | vjepa-transformer-1 | 0.953 [0.928, 0.970] | 0.939 | 0.882 |
| 4.8 | pre | 257 / 1258 | vjepa-transformer-1 | 0.557 [0.411, 0.695] | 0.482 | 0.303 |

### Moderate

| Seconds | Scope | Positive / eligible | Validation choice | Selected AP [95% interval] | Latest AP | Clock AP |
|---:|---|---:|---|---:|---:|---:|
| 0 | overall | 2266 / 3822 | vjepa-gru-0 | 0.984 [0.974, 0.992] | 0.975 | 0.948 |
| 0.8 | overall | 2266 / 3683 | vjepa-gru-1 | 0.983 [0.972, 0.991] | 0.973 | 0.948 |
| 0.8 | pre | 98 / 1515 | vjepa-gru-1 | 0.199 [0.153, 0.289] | 0.168 | 0.097 |
| 1.6 | overall | 2265 / 3541 | vjepa-gru-0 | 0.982 [0.970, 0.990] | 0.972 | 0.948 |
| 1.6 | pre | 195 / 1471 | vjepa-gru-0 | 0.375 [0.299, 0.493] | 0.305 | 0.188 |
| 2.4 | overall | 2264 / 3399 | vjepa-gru-1 | 0.978 [0.962, 0.989] | 0.969 | 0.948 |
| 2.4 | pre | 292 / 1427 | vjepa-gru-1 | 0.462 [0.381, 0.590] | 0.409 | 0.277 |
| 3.2 | overall | 2263 / 3257 | vjepa-gru-1 | 0.970 [0.944, 0.987] | 0.969 | 0.948 |
| 3.2 | pre | 389 / 1383 | vjepa-gru-1 | 0.530 [0.441, 0.657] | 0.490 | 0.362 |
| 4.8 | overall | 2246 / 2973 | vjepa-gru-1 | 0.971 [0.951, 0.985] | 0.969 | 0.950 |
| 4.8 | pre | 568 / 1295 | vjepa-gru-1 | 0.666 [0.572, 0.779] | 0.644 | 0.516 |

## What the curves establish

The validation-selected models rank pre-onset windows above the clock at
all five positive horizons in both collections. At 3.2 seconds the paired
AP gains over the latest image are 0.093 [0.025, 0.162] in the original
collection and 0.040 [0.014, 0.087] in moderate scenes. At 4.8 seconds
the moderate difference narrows to 0.022 [−0.008, 0.064]. These additional
selected-model contrasts were added after interim inspection. Different
encoders and heads prevent attributing the gap solely to memory.

Auxiliary prediction has inconsistent effects. For example, at 1.6 seconds
the original RNN gains about 0.038 pre-onset AP, while the moderate GRU
loses about 0.033. Selection of an auxiliary model on overall validation AP
does not establish an anticipation benefit.

A wider window captures more impending breakdowns. In moderate scenes
pre-onset prevalence rises from 98/1,515 at 0.8 seconds to 568/1,295 at
4.8 seconds. The longer horizon also excludes more short successful runs.
A positive can be moments from onset, so AP at a 4.8-second horizon does
not imply 4.8 seconds of actionable warning. See the separate
[matched-support and lead analysis](https://github.com/sunildkumar/cv_final_project/pull/58).

## Verification and limitations

All 112 fits, 112 CPU scoring jobs and 12 paired validation and test audits
completed. The original test set includes 146 eligible trajectories and the
moderate set 142. Each spans 30 held-out scenes. Checkpoint selection uses
the first maximum overall validation AP with seed 2026. The
[training report and W&B records](https://github.com/sunildkumar/cv_final_project/pull/57)
document the 100-epoch budget, patience 12, input versions and exact commands.
The analysis recomputed every model's AP and the clock AP from saved scores.

The first post-test audit stopped on an obsolete display field. Revision
`cd6dfad` fixed reporting. Moderate 0.8-second validation caught float32
sigmoid rounding of a repeated reset logit. Audit revision `f60afe3` allows
one float32 epsilon of within-episode spread and requires unchanged alert
decisions. The affected gates passed on rerun with the original outputs.
Use the latest audit script for reproduction. Forcing every reset score to
equal the first score of its scene changes AP by at most 0.00144 original
and 0.00082 moderate across both metrics and all horizons. The tables and
curves keep the published predictions.

On Bumbershoot the authoritative gate records are `~/hz-audit-fit-all.log`
and `~/hz-audit-test-fixed.log`. Each group's audit logs are alongside
its frozen selections. The summaries and figures are in
`~/cv-task3-horizons/outputs/curves/{original,moderate}`.
