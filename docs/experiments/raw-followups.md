# Validation-driven raw-token follow-ups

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
