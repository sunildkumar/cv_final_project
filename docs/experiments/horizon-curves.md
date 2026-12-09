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

### Original\n\n| Seconds | Scope | Positive / eligible | Validation choice | Selected AP [95% interval] | Latest AP | Clock AP |\n|---:|---|---:|---|---:|---:|---:|\n| 0 | overall | 1062 / 2910 | vjepa-gru-0 | 0.979 [0.961, 0.992] | 0.967 | 0.878 |\n| 3.2 | overall | 1056 / 2336 | vjepa-rnn-1 | 0.966 [0.944, 0.980] | 0.953 | 0.877 |\n| 3.2 | pre | 178 / 1458 | vjepa-rnn-1 | 0.483 [0.332, 0.639] | 0.390 | 0.190 |\n\n### Moderate\n\n| Seconds | Scope | Positive / eligible | Validation choice | Selected AP [95% interval] | Latest AP | Clock AP |\n|---:|---|---:|---|---:|---:|---:|\n| 0 | overall | 2266 / 3822 | vjepa-gru-0 | 0.984 [0.974, 0.992] | 0.975 | 0.948 |\n| 3.2 | overall | 2263 / 3257 | vjepa-gru-1 | 0.970 [0.944, 0.987] | 0.969 | 0.948 |\n| 3.2 | pre | 389 / 1383 | vjepa-gru-1 | 0.530 [0.441, 0.657] | 0.490 | 0.362 |\n\n\n