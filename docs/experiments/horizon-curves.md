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
