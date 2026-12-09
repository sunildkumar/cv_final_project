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
