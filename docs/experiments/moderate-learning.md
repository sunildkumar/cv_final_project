# Does more moderate training data improve warning?

## Frozen before fitting

Use prior moderate V-JEPA 2 float32 mean embeddings, scene splits and provisional Gemini labels. Discard unresolved timeouts. Only train and validation payloads are opened. At 20 Hz use active complete 16-frame clips, forecasting persistent state 64 frames ahead. Train on observed targets including post-onset. Use equal class weight, then equal episode weight within class. Compare linear logistic and two-layer width-384 GELU MLP with 0.1 dropout. AdamW learning rate 0.001, weight decay 0.01, batch 256, up to 60 epochs with patience eight. Select first maximum observed validation pre-onset AP including successes. Also report all-active pre-onset AP carrying terminal state forward, and successful alarms under the observed validation 5% threshold. This is exploratory validation performance.

For seeds 2026–2028 take nested 35, 70 and 140 training scenes from a seeded permutation. Each seed changes both initialization and scene order. Validation remains fixed. If headroom warrants collection, append 50 fresh training scenes and repeat against the same validation. Consider up to 140 additional scenes after reviewing evidence. No new test evaluation or label corrections.

## Initial scaling evidence

Revision a0f6370, CPU on Bumbershoot2. [Per-run metrics and W&B links](moderate-learning-runs.csv). The 30 fixed validation scenes include 44 successes, 101 timed failures and five unresolved timeouts. Pre-onset evaluation includes all successes. The observed support has 1,422 pre-onset windows. Including all active cutoffs gives 1,594. Values are mean pre-onset AP ± sample standard deviation across three seeds.

| Head | Train scenes | Observed validation | Active validation |
|---|---:|---:|---:|
| Linear | 35 | .545 ± .014 | .432 ± .017 |
| Linear | 70 | .564 ± .008 | .455 ± .009 |
| Linear | 140 | .568 ± .007 | .457 ± .007 |
| MLP | 35 | .619 ± .006 | .522 ± .011 |
| MLP | 70 | .645 ± .007 | .543 ± .015 |
| MLP | 140 | .662 ± .008 | .557 ± .007 |

Resampling validation scenes 2,000 times with replacement, paired across sizes and fixed training seeds (seed 781), gives a 70→140 MLP gain of .0174 with percentile interval [.0006,.0332] observed and .0136 [−.0134,.0366] active. The corresponding linear gains are .0040 [−.0045,.0131] and .0015 [−.0065,.0105]. These intervals omit training-set sampling and selection uncertainty. Validation is also used for checkpoint selection. The first seed improved on both supports and triggered the authorized +50 trial. The full seed set supports testing this increment but leaves the operational gain uncertain.

## Shortcut and annotation checks

The training-only smoothed elapsed-time lookup achieves validation AP .953 overall on observed windows, despite seeing no video. Restricting to pre-onset windows drops it to .395 (prevalence .283), or .277 (prevalence .252) with all active cutoffs. Success-dependent censoring and persistent positives make the overall task much easier.

Training has 461 resolved timeouts. Of these, 347 annotations land at whole seconds and 29 are within 0.8 s of a bowl-inside or drawer-closed predicate transition. Validation counts are 77 and eight out of 101. Five training and two validation timeouts first place the bowl inside after the proposed breakdown. Across all validation rollouts, 73/106 timeouts and 0/44 successes ever close the drawer with the bowl outside. This retrospective event could help audit failure modes. It cannot by itself identify the earliest visible error. Simulator predicates and model confidence are not independent onset ground truth.

### Blinded repeatability

Using seed 20261208, sample 40 distinct training scenes uniformly among those with a numeric onset and then one such timeout per sampled scene. Submit the original video alone to the unchanged Gemini 3.8 Flash prompt through OpenRouter. No previous answer, timing or simulator label enters the request. Keep repeats separate from every training label. Selection excludes initially unresolved calls and cannot estimate agreement on those. Repeating one model measures stability, not accuracy.

All 40 repeats returned a numeric time (zero null disagreements). Total provider cost was $0.15939375. Median absolute drift was 0.5 s, the 75th percentile was 2.625 s and the maximum was 5 s. Only 15/40 agreed within 0.4 s and 21/40 within one 0.8 s observation interval. Seven moved by more than the entire forecast horizon. Interpret precise warning lead cautiously and prioritize a blinded human timing check before investing heavily in additional weak labels.

Raw absolute paired drift distribution in seconds, with no clip identities to preserve blind review:

| Drift | 0 | .2 | .3 | .5 | 1 | 1.5 | 2 | 2.5 | 3 | 4 | 4.5 | 4.94 | 5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pairs | 13 | 1 | 1 | 6 | 5 | 2 | 1 | 1 | 3 | 4 | 1 | 1 | 1 |

The offline queue randomizes presentation order, starts at frame zero, omits model evidence and markers, and only loads the comparison after all decisions, export and explicit reveal. This is procedural blinding. Do not inspect comparison.js or repeat-only.jsonl before reviewing. No human decisions are included.

## Reproduction

Use the locked training environment with W&B credentials. Original runs and histories live in ~/cv-moderate-learning/outputs/curves. The diagnostics JSON is in ~/cv-moderate-extra/outputs on the shared home.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
m=~/cv-task3-moderate-cache/outputs/production/vjepa/manifest.jsonl
l=~/cv-task3-moderate/outputs/annotations/labels.jsonl
run() { uv run --locked --project training --env-file "$HOME/cv_final_project/.env" python -m "cv_final_project.$@"; }
run scene_curves "$m" "$l" outputs/curves
run scene_summary outputs/curves "$m" "$l"
run scene_diagnostics ~/cv-task3-moderate/outputs/production "$l" "$m"
```

On the annotation host, use the prior moderate annotation directory with its original MP4 files. Fresh calls cost money. Preserve the existing ledger on restart. Never publish the reviewer's answers into training automatically.

```sh
uv run --locked --env-file .env python -m cv_final_project.repeat_onsets outputs/moderate-annotations outputs/extra-annotations
uv run --locked python -m cv_final_project.blind_review outputs/extra-annotations outputs/extra-annotations/blind40
```

## Expansion decision recorded before +50 scoring

Keep the original validation set fixed. Append only training scenes 200–249, each with five independent unit-scale π0 attempts, unchanged moderate placement, camera and timing. The scene seed is 3000000 + 100 times the scene index. Policy seeds add one through five. No motor noise. Repeat the exact pooled recipe for all three seeds and both heads at 190 training scenes. Compare observed and all-active pre-onset AP against 140 scenes, paired by validation scene. A separate raw-head experiment uses means computed from the stored FP16 tokens for its matched pooled control. Consider a further 90 scenes only with improvement on both supports and consistent seed direction, or a clear corroborating raw-head gain. Otherwise prioritize human timing calibration. This is a resource decision, not a significance test.

Reproduce the combined figure with:

```sh
uv run --no-project --with matplotlib==3.11.2 python scripts/plot-moderate-learning.py docs/experiments/moderate-learning-runs.csv outputs/extra-annotations/repeat-only.jsonl learning.png
```

### Updated collection decision

While the +50 cache was still being built and before any +50 model score was available, Sunil prioritized measuring the larger scale directly. Proceed to +140 after verifying +50 unless a material quality or capacity problem appears. Preserve every +50 manifest and label row as an exact prefix, append scenes 250–339, and compare 190 and 280 training scenes on the same validation set. This supersedes the conditional resource rule above. No validation or test scenes are added.
