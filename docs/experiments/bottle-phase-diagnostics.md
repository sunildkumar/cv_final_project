# Two-second embedding error and elapsed-time diagnostics

## Shared cohort and review gate

Use the [continuous v1 pooled cache](bottle-continuous-cache.md), versioned
first-terminal event inventory, and the exact [two-second fit-audit
cohort](bottle-fit-audit.md). Match the published label archive against labels
rebuilt from the event inventory. Pin label, event, and pooled index SHA-256
to the existing loaders and verify the global payload against the pinned
index. Every classifier arm uses the same 33,043 fit windows from 700 train
scenes and 1,429 assessment windows from the 30 previously inspected validation
scenes. Expected class counts in continue, fail, complete order are
19,985 / 8,766 / 4,292 in training and 849 / 352 / 228 in validation. Save
ordered row, scene, episode, elapsed endpoint, first-terminal event, and
class metadata. Use the same full-training checkpoints and predictions
as the fit audit at source `c985a2fdf16d04d9517d74b2c2ad97a330626d1c`.
No test access, video encoding, GPU work, predictor fitting, or validation
selection. Run on Floodcity CPU in the pinned uv training environment.
The implementation and run follow review of this protocol.

For intervals, use 2,000 draws from sorted validation scene IDs with
replacement using NumPy default_rng(2026). Include all eligible windows
from a scene each time it is drawn. Share the draws across arms, seeds and
tickets. Use the 2.5th and 97.5th percentiles of defined statistics and save
valid draw counts. For a three-seed arm, calculate each metric for each seed
then average the metrics equally within each draw. The intervals condition on
the fixed models and already-used validation cohort. They are exploratory,
with no adjustment for multiple comparisons.

## P0.3 Failure-specific embedding error

Does the saved global MLP reconstruct two-second futures less accurately
near first-terminal failures than near successful completion? Replay
the three full-training MLPs, seeds 2026, 2027, and 2028, on the validation
current global embeddings. Use the archived training normalization for
current inputs and future targets. For each window, measure squared error
averaged over the 1,024 standardized target features. Compare with current
embedding persistence in the same coordinates. Record full-validation MSE
by seed and verify it against the fit audit using rtol=1e-5 and atol=1e-6.
Hash the three checkpoints and normalization file and verify archived row,
scene, and class alignment. Save row errors for both arms before aggregation.

Compare fail and complete labels with a first terminal in the 1–40 frames
after the current endpoint. These are preterminal observation windows with
an event within the forecast horizon. The terminal may precede the future
endpoint. Bin lead time (terminal frame minus current endpoint) into
1–10, 11–20, 21–30, and 31–40 frames. Within each bin that contains
both classes, calculate the failure minus completion mean MSE and average
the differences with weights proportional to their pooled full-validation
window counts in supported bins. The primary estimate is this lead-time
adjusted contrast for the MLP. Keep its observed bins and weights fixed
for bootstrap draws. A draw missing either class in any required bin is
undefined for that contrast. Report the matched persistence contrast,
MLP minus persistence error within each class, and unadjusted results
for all validation labels as descriptive controls.

Check elapsed-time confounding by repeating the failure minus completion
comparison across joint bins of lead time and absolute elapsed endpoint
(`end // 40`, two-second bins from episode frame zero). For this sensitivity
analysis, require at least five windows from at least two distinct scenes
per outcome in each joint bin. Report supported cells and retained windows,
episodes and scenes before interpreting the sensitivity. Compute paired
intervals with the same fixed-weights rule and report when bootstrap support
is weak. Report raw failure subtype errors for unrecovered grasp miss, tip,
off-target drop and unstable placement, with support in windows, episodes and
scenes. Treat sparse subtypes as descriptive. Lead and outcome are retrospective
stratifiers for analysis. Both errors concern pooled feature reconstruction,
and a class contrast can reflect motion or phase differences as well as error
associated with failure.

## P0.4 Elapsed-time-only event classification

How much event classification performance can absolute elapsed time explain
on the same rows? Fit a single deterministic lookup table on training windows
with elapsed endpoint `t` as its sole feature. Bin by `t // 20` (one-second
bins from rollout frame zero). Add 30 pseudocounts distributed according to
the training class prior to each bin's observed class counts and normalize.
For an unseen bin use the training prior. To align with the current-only head's
inverse-frequency weighted objective, divide these probabilities by the train
class prior and renormalize before argmax. Resolve exact ties in favor of the
training majority, then lowest class index. For unseen bins the decision is
therefore the training majority. Use a constant training-majority comparator,
with the fixed training prior as its probability vector. Neither baseline
takes rollout length, progress fraction, event times, embeddings, or any
future information as an input. The comparison still conditions on the
published cohort's matched-future eligibility.

Report macro-F1 (primary), balanced accuracy, failure precision and recall,
and confusion matrices using the fixed three class order. For classification
metrics use zero for undefined precision or F1 terms. In scene resamples
requiring per-class recall, a draw missing a true class has undefined
balanced accuracy, and a draw missing a true failure class has undefined
failure recall. Compare elapsed minus constant and current minus elapsed,
at minimum, with paired scene intervals. The current-only head is its
archived standard prediction at seeds 2026–2028. Save train and validation
class support per elapsed bin, including unseen-bin counts, plus per-row
predictions and the frozen lookup table. Log configuration, source revision,
the deterministic fitting procedure, and one-step training and validation
scores and cross-entropy in W&B. There is one fit, no iterative training
curve, no epoch selection, and no test score.

The elapsed-only result measures what a clock can predict under this policy,
cohort and window selection. The image classifier may encode elapsed phase
as well as visual state. Differences between the two scores do not estimate
the causal effect of removing phase from the image classifier.

## Deliverables

Produce exact reproduction commands, audited raw inputs and row-level output,
per-seed and aggregate metrics with support and intervals, and plots of embedding
error by lead time and the elapsed-time baseline and current head performance.
Inspect the plots and regress the cohort alignment, train-only fitting and
stratification logic on CPU fixtures. Report limitations and any incomplete
checks alongside the results.
