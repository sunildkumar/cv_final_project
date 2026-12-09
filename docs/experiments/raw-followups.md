# Validation-driven raw-token follow-ups

## Reading guide

All 33 fixed candidates completed training and sealed test scoring. The following reports separate
three research questions and include held-out reproduction commands.

* [Does a longer training horizon improve first-warning timing?](raw-held-out-horizons.md)
* [Does training on more scenes help?](raw-held-out-scaling.md)
* [Does predicting future tokens improve a raw attention head?](raw-held-out-attention.md)

The primary validation comparison pairs seeds 2026–2028 on RTX 4090.
Observed pre-onset AP was .668 ± .010 direct and .670 ± .014 with unit
auxiliary weight. Active pre-onset AP was .570 ± .020 and .569 ± .005,
respectively. Values are means ± sample SD. The small differences give
little evidence for improved validation ranking. The independent execution
audit matched all eight tracked AP/BCE series to W&B across 907 epochs.
[All validation contrasts](raw-validation-family-intervals.csv) share scene
draws and keep thresholds fixed.

The remainder preserves the chronological decision process. References to
pending work describe the stage when each protocol was fixed. All candidate
identities were registered before the first test release. Later test releases
were grouped by completion without changing the pending settings.

The primary observed test pre AP moved from .518 to .532 with auxiliary
supervision. Mean timely alerts moved from 10.7 to 9.7 of 98 failures.
The strongest consistent evidence came from increasing the number of
training scenes. Longer training horizons also improved first-warning
timing, with increased test alarms on successful rollouts.

## Decision plan before validation results

Keep the [first comparison](raw-token-forecast.md) intact. Only train and
validation diagnostics may guide new fits. The same held-out episodes were
studied in earlier pooled forecasting work, so final evaluation is exploratory.
Use the same moderate splits, provisional labels, 3.2 s target, no augmentation,
seed 2026 for screening, effective batch 64, first maximum observed validation
pre-onset AP and original stopping rule. Compare held-out results only after
freezing the selected configurations together.

1. If the unit auxiliary loss contributes weak shared gradients (probe norm
   ratio below 0.3 in early production or persistently in qualification),
   compare coefficients 10 and 100 against 0 and 1. The qualification ratio
   ended at .0065. Monitor clipping, persistence skill, BCE, gradient direction
   and divergence. Keep completed runs even if the auxiliary target hurts.
2. If train ranking rises while validation stalls or BCE separates, try a
   one-block raw control, a narrower pooled MLP (width 512), or stronger
   dropout (0.3). Pair any auxiliary comparison on the same architecture.
   If optimization instead stagnates or oscillates with heavy clipping,
   compare a lower rate (0.00003) with the original 0.0001. Record the
   triggering evidence and exact chosen runs before launching each branch.
3. If grouped data curves and fit gaps justify more examples, append fresh
   randomly sampled training scenes only. Preserve original manifest identity
   and ordering, freeze all validation/test rows and annotations, and compare
   identical training settings. Extra data also increases updates per epoch.
4. Repeat the original raw versus unit-auxiliary comparison and the strongest
   screened positive coefficient against its matching raw baseline using
   seeds 2027 and 2028. Share the baseline where possible. Include null or
   negative paired results. Report individual effects, mean and sample spread.
   Avoid treating three seeds as a definitive significance test.

Select the best epoch by pre-onset AP within each run. Rank screened settings
by the same validation metric, breaking ties lexicographically by run path.
For replicated comparisons retain every seed. Do not choose a seed by test
performance. Freeze the original arms, prespecified replicated comparisons
and any selected changed-capacity or expanded-data comparison together.

## Operational sensitivity

Keep the historical observed-success threshold. Separately calibrate the
same 5% successful-rollout alarm cap on **all active validation inputs**,
including late clips with censored forecast targets. Freeze both thresholds
before testing. Report active false alarms and first-warning lead under this
deployment calibration. A timely first alert must precede provisional onset
by at most 3.2 s. Longer minimum-lead counts retain all failures in the
denominator. Unresolved timeouts remain excluded.

## Reproduction conventions

Use the same environment, cache and labels as the first comparison. The
follow-up CLI adds seed, depth, pooled hidden width, dropout, weight decay,
W&B variant tag and paired base-manifest arguments for train-only expansion.
The comparison tool checks selection artifacts and shared initialization,
order and dropout RNG digests before writing the final test catalog.

### Expansion decision

The separate compact training-size check used 35, 70 and 140 training
scenes. Observed validation pre-onset AP rose from .614 to .637 to .653
for seed 2026 and .626 to .649 to .666 for 2027. Full-active results
were less uniform. This supports trying 50 additional scenes while
retaining the original comparison. It does not guarantee improvement.
Compare the same pooled, raw and unit auxiliary settings on the expanded
set as resources permit. Include realized update counts alongside epochs.
The extension stage copies only new eligible training arrays to local NVMe,
checks SHA-256 and builds a merged compact mean archive. It preserves
base order and immutable validation and test identities. Raw training
rechecks staged payload hashes and releases disposable local pages after
copying each sample to retain shared base cache residency.

### Initial gradient decision and annotation sensitivity

On the first production probe, the shared classification gradient norm
was 45.01 and the unit auxiliary norm was 0.0974 (ratio 0.00216,
cosine 0.0223). This triggered the prespecified 10 and 100 comparisons.
No model scores on test inform that choice.

After freezing all choices, independently recompute warning lead and
pre-onset AP after shifting every timed failure onset by −0.8 and +0.8 s.
Keep scores, thresholds, successes, membership and input support unchanged.
Clip shifted times to the recording boundaries and report the count. This
is a descriptive perturbation. It cannot reproduce disagreement about
which breakdown mattered, inconsistent shifts or missing annotations.
In the separate repeatability check, seven of 40 training timestamps moved
by more than 3.2 s. Uniform shifts do not capture that uncertainty.

### Capacity and replication decisions

At epoch 22, the 4,528-wide pooled head reached train/validation pre-onset
AP .726/.655. By epoch 23 its train/validation balanced BCE was .171/.228.
This gap motivates a narrower two-layer pooled MLP (width 512) with otherwise
identical settings. Queue seeds 2027 and 2028 for the three original arms
regardless of the eventual direction of their paired validation differences.
Use the same probe sampling seed across model seeds to avoid changing the
examples used to compare gradient scales.

The original raw head reached training pre-onset AP .795 and validation
.651 at epoch seven, with balanced BCE .139/.208. This triggered the
one-block control, keeping width, initialization seed, optimizer and
selection unchanged. Removing the second block reduces capacity and also
changes the computation available to the CLS token.

### Nested data comparison

Preserve 140 original training scenes, then 190 and 280 nested scenes.
The validation and test sets stay unchanged. Before seeing either expanded
result, prioritize matched raw and pooled fits at all three sizes. Repeat
unit auxiliary fits as resources permit. Use seed 2026, the original arm
settings and full training sets. Compare observed and active validation
pre-onset AP and deployment alarm sensitivity against same-hardware controls.
A larger set also gives more optimizer updates per epoch, and annotation
missingness can differ. This comparison does not isolate those mechanisms.

Use the intermediate manifest and labels as a required prefix when staging
the largest set. Reuse identical arrays by content hash in private local
storage, cap local staging to leave host disk headroom, and read overflow
from verified shared arrays. This changes storage placement only. Preserve
the shuffled sample order. The two GPU types showed different CUDA RNG
digests despite matching initial weights and sample order, motivating
additional same-host controls for architecture and loss comparisons.

### Independent repeat sensitivity

Freeze predictions, selected epochs and both thresholds from primary labels.
The independent repeat covers initially timed validation failures. Exclude
episodes unresolved on repeat from both sides of this comparison, and retain
all validation successes. Recompute targets and leads separately for each
reference. Report both reference-specific pre-onset AP and AP on the stricter
intersection where the input precedes both onset times. The latter holds
input membership fixed even when positive labels change. No repeated label
is used for fitting, checkpoint selection or threshold calibration.

## Validation evidence

The [per-fit table](raw-validation-table.csv) includes exact revisions,
W&B links, checkpoints, optimization diagnostics and alarm counts. Paths
are relative to `~/cv-task3-token-training/outputs` on Bumbershoot.
The [repeat table](raw-validation-repeat.csv) contains only aggregate metrics.
All results below use the same 30 validation scenes, 44 successes and 101
initially timed failures. These initial analyses preceded the first test release.

### Does adding 50 training scenes help?

Observed pre-onset AP uses 1,422 windows. Active scoring includes decisions
near termination and assumes the terminal state persists. The capacity-matched
pooled MLP uses the same validation selection rule in all six fits.

| Seed | Observed 140 | Observed 190 | Active 140 | Active 190 |
|---|---:|---:|---:|---:|
| 2026 | .678 | .651 | .572 | .568 |
| 2027 | .649 | .701 | .512 | .618 |
| 2028 | .673 | .679 | .553 | .601 |
| Mean | .667 | .677 | .546 | .596 |

Observed AP varies in direction across seeds. Sample standard deviations are
.016 and .025 respectively. The active comparison looks more promising,
although one seed declines slightly. The additional 250 training attempts
yielded 65 successes, 178 timed failures and seven unresolved exclusions.

### Would a second annotation count the same first warning?

The repeat used the same Gemini prompt. It retained 97 timed failures, with
13 timestamps moving by more than 3.2 s. These annotations are provisional.
For each original seed-2026 fit, hold the active threshold fixed at its
primary calibration (two of 44 successes alerted). Count the first alert
only. Timely means positive lead up to 3.2 s inclusive. Neither includes
misses. Paired counts are ordered both / primary only / repeat only / neither.

| Model | Timely | Also ≥0.8 s lead | Active pre AP primary → repeat | Common pre AP primary → repeat |
|---|---|---|---|---|
| Pooled | 4 / 8 / 4 / 81 | 2 / 5 / 3 / 87 | .570 → .534 | .444 → .451 |
| Raw | 7 / 10 / 6 / 74 | 2 / 7 / 4 / 84 | .590 → .548 | .477 → .476 |
| Auxiliary | 5 / 13 / 5 / 74 | 0 / 6 / 6 / 85 | .569 → .513 | .431 → .430 |

Many individual warnings change status. The AP difference shrinks on the
common subset. Restricting to times before both annotations also removes
some of the easiest near-onset decisions. Neither annotation is human truth.

Regenerate both tables from the reporting checkout using this Bash command
with the locked training environment. The checked-in tables strip the
absolute output prefix. Restrict the directory list to the snapshot rows to
reproduce an earlier snapshot.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2
root=~/cv-task3-token-training/outputs
mapfile -t fits < <(find "$root/production" "$root/followups" -name selection.json -printf '%h\n' | sort)
py=~/cv-task3-token-training/training/.venv/bin/python
"$py" -m cv_final_project.raw_repeat ~/cv-moderate-extra/outputs/annotations/validation-repeat-v1.jsonl /tmp/validation-repeat.csv "${fits[@]}"
"$py" -m cv_final_project.raw_table /tmp/validation-table.csv "${fits[@]}"
```

### Five-annotation sensitivity specified before rescoring

Reuse selected validation scores and active thresholds unchanged. For each
initially timed failure, drop nulls from five same-model, same-prompt onset
labels. Exclude and count any episode with no numeric label. Define F as
an untruncated Gaussian CDF with the sample mean and sample standard
deviation. One distinct time gives a point mass. Repeat with the empirical
CDF, preserving ties and multimodality. Successes always have target zero.

For each active cutoff t, the persistent soft target is q = F(t + 3.2).
Average squared score error against q over windows. Adding mean q(1−q)
gives expected binary Brier error under the reference distribution. The
class-balanced training objective can distort absolute probabilities.
At the first threshold crossing credit F(t + 3.2) − F(t) for timely
warning. Also require at least 0.8 s lead, including equality, in a second
column. Average over failures with zero for misses. Count successful
episodes with any alarm separately. Observed-only sensitivity filters
cutoffs before finding the first crossing, keeping the active threshold.
The distribution describes repeated model judgments and may share
systematic bias. Gaussian tails extend outside physical episode time.

```bash
"$py" -m cv_final_project.raw_uncertainty ~/cv-moderate-extra/outputs/annotations/five-val-v1.jsonl /tmp/validation-soft.csv "${fits[@]}"
```

The [full sensitivity table](raw-validation-soft.csv) covers all completed
fits in this snapshot. Validation annotation SHA256 is
`9f8e6a38589b7d5132746d452a7385eba760c6787acfdfc36ef946765b2642d4`.
All 101 failures retained at least one numeric time. The original three
models each alerted on two of 44 successes at their unchanged active
thresholds. Over 3,907 active windows, lower squared error is better.
Warning percentages average first-alert credit over the 101 failures.

| Seed 2026 | Gaussian soft MSE | Expected binary Brier | Gaussian timely / ≥0.8 s | Empirical timely / ≥0.8 s |
|---|---:|---:|---:|---:|
| Pooled | .0559 | .0812 | 10.9% / 5.9% | 10.2% / 6.2% |
| Raw | .0787 | .1040 | 12.4% / 7.0% | 14.2% / 7.8% |
| Auxiliary | .0609 | .0862 | 11.7% / 6.6% | 14.4% / 8.4% |

The pooled head has the smallest probability error among these three.
Raw and auxiliary trade places on warning credit across distribution
assumptions. All three earn limited credit for useful lead time. Calibration
used these validation successes, so their alarm rate is descriptive.

### Horizon ablation before additional fits

Use the original 140 moderate training scenes. Fit the 25M pooled head
separately for 16, 32, 64 and 96 frames (0.8, 1.6, 3.2 and 4.8 s) with
seeds 2026–2028, reusing existing 64-frame fits. Prioritize the 32-frame
raw and unit auxiliary pair at seed 2026 when slots permit. Preserve
all other settings, including first strongest observed pre-onset AP
selection, support masking and weighting. Residual prediction uses exactly
H/16 clips ahead. Evaluate full active windows at both the native and common
3.2 s target. Report prevalence alongside AP, first-warning lead, missed
cases, successful false alarms and Gaussian and empirical five-label credit.
Keep each fit's own active validation threshold fixed across scoring windows.
Shorter windows have fewer positives and less opportunity for timely credit.
No test release or checkpoint changes from this comparison.

### Matched raw attention with 50 more scenes

Both seed-2026 fits used RTX 4090. The expanded fit selected epoch 12 of
20, with training pre-onset AP .868. Validation observed pre-onset AP
rose .679 → .701, and active pre-onset AP rose .592 → .637. At two
success alarms each, timely first alerts rose 17 → 21 of 101 failures and
warnings at least 0.8 s ahead rose 9 → 15. Gaussian timely credit rose
12.4% → 21.0%. Of 97 jointly timed repeats, only eight expanded-model first
alerts were timely under both annotations. This single-seed gain warrants
replication. Most first alerts still arrived late (75 of 101).

### Reproducing the nested comparison

Use the [original preparation](raw-token-forecast.md) and locked GPU
environment. Select a fresh output root for reproductions. Run on a leased
device with W&B credentials already loaded. Use each row's Git revision.
The 190-scene token manifest SHA256 is
`d94ca0ca8f1a5706ea93f2eb50e6ba9e064b159bc5077a8814edf2217096bf4a`.
Its label SHA256 is
`a4da3c7ecde0fc4e55257c626976febe5c3c731033412221caba372d37f9c6f3`.

```bash
export PYTHONPATH=src
py=~/cv-task3-token-training/training/.venv/bin/python
root=~/cv-task3-token-training/outputs
base=~/cv-task3-tokens/outputs/production/manifest.jsonl
labels=~/cv-task3-moderate/outputs/annotations/labels.jsonl
extra=~/cv-moderate-extra/outputs/merged-50
local=/tmp/sunil-task3-extension
inputs=(--manifest "$extra/tokens.jsonl" --labels "$extra/labels.jsonl" --base-manifest "$base" --base-labels "$labels")
"$py" -m cv_final_project.raw_extension "${inputs[@]}" --base-pooled "$root/pooled-train-val.npz" \
  --output "$root/pooled-extra50.npz" --local-extra "$local"
for seed in 2026 2027 2028; do
  suffix=-seed$seed
  if [[ $seed == 2026 ]]; then suffix=; fi
  "$py" -m cv_final_project.raw_train fit "${inputs[@]}" --device gpu --wandb online \
    --workers 1 --arm pooled --seed "$seed" --tag extra50 --pooled-cache "$root/pooled-extra50.npz" \
    --output "$root/followups/extra50$suffix/pooled"
done
"$py" -m cv_final_project.raw_train fit "${inputs[@]}" --device gpu --wandb online \
  --workers 2 --arm raw --seed 2026 --tag extra50 --local-extra "$local" --allow-shared-extra \
  --output "$root/followups/extra50/raw"
```

The paired raw run staged a second copy on BS2 at 63003ff, adding
`--local-limit-gib 18` and a different archive destination to the staging
command. Its means matched BS1 exactly. The original pooled seed replicas
use the original fit command with the seed changed and output directories
`followups/seed2027/pooled` and `followups/seed2028/pooled`.

### Reproducing the horizon comparison

Use ad55607 for new fits. Reuse the original means archive, definitions
and optimizer defaults. The following Bash commands use the environment
and paths above. Select only completed directories from the linked snapshot
when reproducing interim results. Native and common rows coincide at 64
frames and are stored once. Common scoring retains absolute scores.

```bash
for seed in 2026 2027 2028; do
  for h in 32 16 96; do
    tag=h$h-seed$seed
    "$py" -m cv_final_project.raw_train fit --manifest "$base" --labels "$labels" \
      --device gpu --wandb online --workers 1 --seed "$seed" --arm pooled \
      --pooled-cache "$root/pooled-train-val.npz" --horizon-frames "$h" --tag "$tag" \
      --output "$root/horizons/$tag/pooled"
  done
done
mapfile -t hz < <(find "$root/horizons" -name selection.json -printf '%h\n' | sort)
for module in raw_horizons raw_horizon_intervals; do
  "$py" -m cv_final_project."$module" ~/cv-moderate-extra/outputs/annotations/five-val-v1.jsonl \
    /tmp/"$module".csv "$root/production/pooled" "$root/followups/seed2027/pooled" \
    "$root/followups/seed2028/pooled" "$root/production/raw" "$root/production/aux" "${hz[@]}"
done
```

Resample the 30 validation scenes together across arms and seeds, 2,000
multinomial draws with seed 2026. Hold trained models and active thresholds
fixed. Report exploratory percentile intervals for common-window metric
differences versus each seed's own 3.2 s fit. Shared draws preserve scene
correlations when averaging seeds. Intervals omit retraining, selection,
threshold uncertainty and multiple comparison correction.

### Bounded candidate list before any held-out scoring

Close tuning. Keep all completed candidates, including negative outcomes.
For every fit retain the first epoch maximizing observed validation
pre-onset AP at its native horizon. Freeze both thresholds from validation
only, using observed and full-active successful trajectory maxima separately.
The primary raw versus unit-auxiliary comparison uses all three matched
4090 seeds. Average metrics equally across seeds and show sample spread.
Do not choose a seed. The primary endpoint remains observed pre-onset AP
at 3.2 s. Deployment sensitivity uses full-active calibrated thresholds.

* Original 140 scenes, 3.2 s, seeds 2026–2028, pooled/raw/unit auxiliary.
* Nested 190 and 280 scenes, 3.2 s, three pooled seeds and seed-2026 raw.
  Use a matching 3090 original raw control for 280 and the original 4090
  control for 190. Preserve both originals.
* Original 140 scenes, pooled 0.8/1.6/4.8 s for all three seeds and raw
  versus unit auxiliary at 1.6 s for seed 2026.
* Original 140 scenes, seed 2026, 3090 coefficient 10 and 100 screens
  versus matched raw. Report hardware differences for the unit comparison.
  No coefficient was selected for replacement of the primary pair.
* Include width-512 pooled and one-block raw controls on the original data,
  seed 2026, 3.2 s. Prioritize the smaller pooled control. Mark any
  unfinished run pending and explain any omitted family.

Review at 18:00 ET December 9. Seal completed families by hash before
test. Record pending candidates at the same time and seal them separately
after completion with no test-driven changes. Test scoring remains on hold.
The five-label analysis covers validation only. Test onset-shift sensitivity
reuses the fixed decisions. Earlier campaigns saw this test set.

The [machine-readable registry](../../src/cv_final_project/raw_campaign.py)
fixes 33 candidate identities, including pending fits, hardware and exact
cohort hashes. Print status without opening test predictions via
`"$py" -m cv_final_project.raw_campaign "$root"`. To create an immutable
catalog, append `--families` with the completed family names and
`--seal NEW_FILE`. This checks each configuration, best epoch, selected
checkpoint and validation predictions. Auxiliary arms must match their raw
control on initialization, order and CUDA RNG at every shared epoch.
A catalog is a record of selection. Test release is a separate decision.

### Three-seed pooled validation horizon results

Across 3,907 active windows, the 1,594 pre-onset or successful windows
have 25.2% prevalence under a common 3.2 s target. Each fit alarms on two
of 44 successes at its own validation-calibrated threshold. Entries average
seeds 2026–2028. Timely and ≥0.8 s columns count failures out of 101.
Only the first two metric columns change target with training horizon.
[Per-seed W&B and scores](raw-validation-horizons.csv) and
[paired scene intervals](raw-horizon-intervals.csv) provide details.

| Train seconds | Native pre prevalence | Native pre AP | Common pre AP | Timely | ≥0.8 s | Gaussian credit | Empirical credit |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.8 | .063 | .267 | .549 | 17.7 | 11.3 | .137 | .129 |
| 1.6 | .127 | .423 | .554 | 17.0 | 8.0 | .125 | .121 |
| 3.2 | .252 | .546 | .546 | 11.7 | 5.7 | .091 | .088 |
| 4.8 | .361 | .646 | .562 | 19.3 | 11.7 | .224 | .206 |

At a common target, training 4.8 s ahead raised Gaussian first-warning
credit by 12.1, 12.2 and 15.7 percentage points across seeds. The mean
difference was 13.4 points (paired scene interval 9.9 to 17.2). Primary
timely counts increased by 9, 3 and 11. Common pre-onset AP differences
had mixed signs, averaging +.016 (−.023 to +.066). The mean of seed-level
median signed leads among alerted failures moved from −4.28 to −1.25 s.
Most first alarms still came late.

### Held-out five-annotation diagnostic fixed before test access

Lock all 33 candidates in registry revision 14a72f4. Seal the completed
12 pooled horizon fits together. Remaining campaigns keep their fixed
settings and order independent of all held-out results. Use no test-based
changes. The specific validation-motivated contrast is 4.8 versus 3.2 s
training under a common 3.2 s scoring window, averaged over paired seeds.
Report all horizons, including native scoring. Keep primary hard observed
metrics and active sensitivity. The following additional diagnostic uses
all active decisions and each fit's frozen active validation threshold.

For every originally timed test failure retain its original timestamp
and request four blinded same-prompt, same-model draws. Keep valid times
and report missingness. Match episode, split, scene and video hash. Use
the exact validation rules above for Gaussian, empirical and original
hard first-warning credit, both any positive lead up to 3.2 s and at
least 0.8 s through 3.2 s inclusive. Misses score zero. Report actual
successful-rollout false alarms at fixed thresholds even when they exceed
the validation rate. Repeat the shared 2,000-draw paired scene bootstrap
on the 30 test scenes, fixed thresholds and seed 2026. Do not optimize on
annotations, alarm rates, differences or intervals. Interpret as an
exploratory held-out check because this benchmark informed prior work.

[Held-out pooled horizon results and commands](raw-held-out-horizons.md)
cover the 12 released fits. No other release is implied.

### Doubling original training scenes

All nine capacity-matched pooled scaling fits completed. Means and sample
standard deviations use three seeds. Each row uses the same 30 validation
scenes, the native 3.2 s target and separately calibrated active thresholds.
Gaussian credit and hard timely counts use 101 failures.

| Training scenes | Observed pre AP | Active pre AP | Timely count | Gaussian credit |
|---:|---:|---:|---:|---:|
| 140 | .667 ± .016 | .546 ± .031 | 11.7 ± 2.5 | .091 |
| 190 | .677 ± .025 | .596 ± .026 | 20.3 ± 3.2 | .183 |
| 280 | .683 ± .008 | .610 ± .009 | 17.7 ± 5.9 | .145 |

Larger training sets improved average ranking. First-warning credit peaked
at the intermediate size. The same 44 successful validation trajectories
calibrated each threshold, so these alert counts are sensitive to their
specific maximum scores. This comparison remains separate from the
released horizon evaluation.

The 280-scene extension adds 700 attempts and 679 eligible training examples
over the original cohort. At 63003ff use the 190-scene recipes with
`merged-140`, `extra140` and `pooled-extra140.npz` replacing their 50-scene
counterparts. Add the following staging arguments, where the existing
50-scene files are preserved.

```bash
--prefix-manifest ~/cv-moderate-extra/outputs/merged-50/tokens.jsonl \
--prefix-labels ~/cv-moderate-extra/outputs/merged-50/labels.jsonl \
--local-limit-gib 48
```

The stage verified the prefix and bound the larger input hashes recorded
in the candidate registry. Of the additional eligible episodes, 452 used
local storage (51,535,471,104 bytes) and 227 used shared arrays. The pooled
archive SHA256 is
`031c08c4ed8f1b75ce77980442ae5dfb11598a8688a2ab8dbb3fea13abdbf66a`.
It contains 1,491 eligible training and validation episodes.

### Next sealed families

The [eight-fit second catalog](raw-scaling-narrow-seal.json) covers six
expanded pooled fits, the narrow control and the 190-scene raw fit.
Retain the identical active threshold and five-annotation test diagnostic
per fit. Compare paired differences in ranking, primary, empirical and
Gaussian timely credit, credit at least 0.8 s ahead, and actual success
alarms relative to each matching original 3.2 s arm. Apply the same 2,000
shared scene draws, seed 2026. Report the raw contrast only when its
original comparator is also released. No new annotation or selection.
The remaining fixed families will use this same secondary diagnostic
where applicable, with their documented hardware and horizon comparators.

[Held-out scaling and narrow-head results](raw-held-out-scaling.md) cover
the seven pooled fits in the second release.

### Shorter raw horizon and depth controls

The [short pair](raw-short-pair-seal.json) passed the shared initialization,
minibatch and CUDA RNG checks. At 1.6 s the original 4090 raw model selected
epoch 16 with observed / active validation pre AP .485 / .454. Adding
aligned residual prediction selected epoch 24 with .511 / .481. Use
ad55607, the raw and auxiliary fit commands with `--horizon-frames 32
--tag h32-seed2026 --workers 2` and output
`horizons/h32-seed2026/{raw,aux}`. Both use seed 2026.

The [one-block control](raw-shallow-seal.json) has 12,600,321 parameters.
At 3.2 s, validation observed / active pre AP was .654 / .547 compared
with .679 / .592 for the original two-block raw classifier. The smaller
model still reached training pre AP .956 at its final epoch while validation
fell to .646. Use bcca281, original raw settings and `--depth 1 --tag shallow
--workers 2`, output `followups/shallow/raw`. Both controls are single seed.

[Held-out attention controls](raw-held-out-attention.md) cover the released short pair and one-block baseline.

### Auxiliary weighting and matching controls

The coefficient screens used the same seed-2026 initialization and order
as the 4090 pair, but CUDA RNG digests differ between GPU types. Compare
them with a separate 3090 raw fit whose order and per-step RNG match.
Only the unit coefficient belongs to the replicated 4090 comparison.
The 100-weight result is single-seed exploratory. The bounded registry
closed further tuning before the first test release.

| 3090 arm | Best epoch | Observed pre AP | Active pre AP | Token skill | Weighted auxiliary / classification gradient norm |
|---|---:|---:|---:|---:|---:|
| Raw | 8 | .665 | .540 | — | — |
| Weight 10 | 8 | .659 | .539 | .361 | 2.12 |
| Weight 100 | 24 | .682 | .597 | .408 | 9.13 |

Gradient ratios compare auxiliary and binary classification losses on one
fixed first-block probe. Both weighted runs clipped every optimizer step
in the selected epoch. Probe cosines were −.037 and −.009. The larger
weight increased token reconstruction skill and also improved validation
ranking in this one comparison. No same-host unit coefficient was run.
Do not interpret this as an isolated dose response.

Use bcca281 on RTX 3090 for the matched original and weight screens. On
4090 use the same original settings for raw and auxiliary replicates,
changing seed to 2027 and 2028, workers to two, tag to replicate, and
output to `followups/seed$seed/$arm`. Use the paths and variables above.

```bash
for tag in bs1match lambda10 lambda100; do
  arm=aux; coefficient=${tag#lambda}
  if [[ $tag == bs1match ]]; then arm=raw; coefficient=1; fi
  "$py" -m cv_final_project.raw_train fit --manifest "$base" --labels "$labels" \
    --arm "$arm" --coefficient "$coefficient" --tag "$tag" --workers 1 \
    --seed 2026 --device gpu --wandb online --output "$root/followups/$tag/$arm"
done
```

For the 280-scene raw scaling fit at 63003ff, use one worker on RTX 3090
with the 280-scene path substitutions and local staging described above.
