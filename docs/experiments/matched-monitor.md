# Can a monitor distinguish attempts from the same scene at the same time?

Use the [frozen moderate protocol](moderate-monitor.md) and the original
monitor campaign. This analysis performs no fitting or checkpoint selection.
The original test results were already known. Compare cohorts descriptively.

Reconstruct labels from raw onset seconds at 20 Hz. Exclude unresolved
timeouts and terminal frames. Keep cutoffs containing an active successful
episode and at least one post-onset positive, matching the campaign's AP
definition. Average AP equally across these cutoffs. At fixed elapsed time,
the clock ties and its AP equals positive prevalence.

Then compare every post-onset attempt against every still-negative attempt
in the same initial scene at the same eligible cutoff. A negative can be
a successful rollout or an earlier phase of another timeout. Give ties half
credit. Average pairs within each scene and cutoff, eligible cutoffs within
each scene, then contributing scenes equally. Scenes without a comparable
pair contribute nothing. The paired metric therefore describes an informative
subset. A constant reset score and elapsed time both tie within every pair.

Intervals are percentile summaries of 5,000 bootstrap draws of contributing
scenes with replacement (seed 2026). Each model sees the same draws. They
describe scene sampling variation conditional on one set of fitted models,
one annotation pass and the observed eligible cutoffs. Repeated clips and
pairs are correlated. A narrow interval for a constant baseline is mechanical.

## Reproduction

Run after the validation gate and test audit on Bumbershoot or equivalent
copies. The script independently checks window membership, label alignment,
clock agreement and matched AP against each exported summary.

```sh
run() { uv run --locked --with matplotlib==3.11.2 python -m cv_final_project.matched_monitor "$@"; }
train=~/cv-task3-moderate-training/outputs
run ~/cv-task3-monitor/outputs/monitor ~/cv-task3-cache/outputs/production/vjepa/manifest.jsonl ~/cv-task3-pilot/outputs/gemini326/labels.jsonl outputs/matched-original --reset "$train/original-reset"
run "$train/moderate" ~/cv-task3-moderate-cache/outputs/production/vjepa/manifest.jsonl ~/cv-task3-moderate/outputs/annotations/labels.jsonl outputs/matched-moderate
```

Each output directory contains matched.json for all methods and matched.png
and matched.pdf highlighting the four input controls.

## Original held-out results

The original nine fits used revision `64cc299`. The reset control used
`e2a222b`. All used seed 2026 and first maximum validation AP. See the
[monitor campaign](task3-monitor.md) and [reset campaign](moderate-monitor.md)
for training, controls and W&B. Of 150 held-out episodes, four unresolved
timeouts were excluded. All 2,910 eligible test windows matched the
independent reconstruction. The AP comparison retained 31 cutoffs.
Matching the scene too left 711 pair comparisons across 21 informative
scenes. Differences use the same sampled scenes on both sides. Units are
fractions throughout. Model comparisons are exploratory and unadjusted.

| Method | Matched AP | Pair accuracy [95% interval] | Difference vs latest [95% interval] |
|---|---:|---:|---:|
| reset-mlp-0 | 0.553 | 0.500 [0.500, 0.500] | -0.414 [-0.460, -0.360] |
| clock | 0.544 | 0.500 [0.500, 0.500] | -0.414 [-0.460, -0.360] |
| dino-mlp-0 | 0.781 | 0.914 [0.860, 0.960] | 0.000 [0.000, 0.000] |
| vjepa-mlp-0 | 0.793 | 0.927 [0.870, 0.974] | 0.013 [-0.038, 0.072] |
| vjepa-mlp-1 | 0.799 | 0.933 [0.877, 0.978] | 0.019 [-0.032, 0.077] |
| vjepa-rnn-0 | 0.793 | 0.920 [0.825, 0.981] | 0.006 [-0.071, 0.074] |
| vjepa-rnn-1 | 0.799 | 0.941 [0.880, 0.982] | 0.027 [-0.022, 0.083] |
| vjepa-gru-0 | 0.811 | 0.957 [0.913, 0.988] | 0.043 [0.001, 0.096] |
| vjepa-gru-1 | 0.800 | 0.919 [0.816, 0.981] | 0.005 [-0.082, 0.078] |
| vjepa-transformer-0 | 0.797 | 0.926 [0.858, 0.976] | 0.012 [-0.043, 0.071] |
| vjepa-transformer-1 | 0.805 | 0.922 [0.836, 0.978] | 0.008 [-0.062, 0.072] |

The latest image distinguishes attempts even after holding scene and time
fixed. The video MLP's advantage over that image is small and uncertain.
The plain GRU has a larger point estimate. Its interval barely excludes
zero before accounting for multiple comparisons. The image and video
encoders also differ, so this cannot isolate the value of temporal context.
