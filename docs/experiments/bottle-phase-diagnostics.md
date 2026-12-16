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

## Reproduction and verification

Source `99aefaaa9ab3e369dd268a93a3e063b5ea6b9a28`, Floodcity CPU.
Use a fresh checkout of that revision and the existing locked training
environment. Set `OUT` to a new directory. The run writes `config.json`,
`results.json`, and `rows.npz`, which includes row-level errors, membership,
lookup table, probabilities, decisions and scene draws. The completed run
and inspected `phase.png` are at
`/millcreek/home/sunil/cv-bottle-phase-99aefa/outputs/phase`.
[W&B run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/bb6cs7t0)

```bash
set -e
set -a
source ~/cv_final_project/.env
set +a
export WANDB_ENTITY=cv-final-project WANDB_DISABLE_CODE=true WANDB_CONSOLE=off
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=''
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-lightning-cu128"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
"$uv" run --project training --locked --no-sync python -u -m cv_final_project.bottle_phase_diagnostics \
  ~/cv-bottle-stream-pilot/outputs/pilot \
  ~/cv-bottle-raw-cache/outputs/v1/pooled \
  ~/cv-bottle-raw-events/outputs/events.json \
  ~/cv-bottle-fit-audit/outputs "$OUT"
"$uv" run --no-project --with matplotlib==3.11.2 python scripts/plot-bottle-phase-diagnostics.py \
  "$OUT/results.json" "$OUT/phase.png"
```

The rebuilt event labels matched the archived arrays. Row, scene and target
alignment matched the audit archives at all three seeds. The CPU replay
matched full-validation MLP MSE within 6.0e-8 for every seed, and each
archived current-only F1 reproduced within 1e-12. A second calculation
from the saved NPZ reproduced every clock decision with exact fractions,
the clock confusion matrix, and both matched MLP point estimates.
The four new CPU tests and 17 related tests passed in the locked training
environment. A synthetic test caught an integer output buffer for an empty
bootstrap stratum during implementation. A float output buffer now handles
that case and preserves undefined draws.

## P0.3 Results on the two-second validation windows

Errors are in standardized embedding MSE, averaged across dimensions and
windows. MLP statistics average fixed seeds 2026–2028. Overall MLP errors
by seed were 0.41594, 0.41319 and 0.41431. Persistence was 1.13334.

| Window label | Windows / episodes / scenes | MLP | Persistence | MLP minus persistence [95% scene interval] |
|---|---:|---:|---:|---:|
| Continue | 849 / 127 / 30 | 0.402 | 1.189 | −0.786 [−0.901, −0.673] |
| Fail | 352 / 88 / 29 | 0.523 | 1.313 | −0.790 [−0.893, −0.685] |
| Complete | 228 / 57 / 26 | 0.292 | 0.651 | −0.359 [−0.423, −0.309] |

Failure minus completion MSE was **+0.231 [0.138, 0.348]** for MLP and
+0.662 [0.517, 0.811] for persistence after matching on time to the event.
All four lead bins contributed 88 fail and 57 complete windows each. The
MLP reduced the gap by 0.431 [0.321, 0.538]. All 2,000 scene draws were defined.

The added elapsed-time restriction retained five joint cells with 73
failure windows from 24 episodes and 13 scenes and 168 completion windows
from 56 episodes and 25 scenes. It retained 21% of the eligible failure
windows and 74% of completion windows. Four supported cells fell at 4–6 s
elapsed and one at 6–8 s. Within this overlap subset, the MLP gap was
+0.349 [0.090, 0.843] and persistence gap +0.481 [0.196, 0.939].
The MLP reduced the gap by 0.133 [0.005, 0.234], with 1,983 of 2,000 draws
defined. The wider intervals and narrower support limit interpretation of
the shift in the estimate. The excess MSE persists in the observed overlap,
which can still include different motion and positions within each time bin.

| First-terminal failure subtype | Windows / episodes / scenes | MLP MSE | Persistence MSE |
|---|---:|---:|---:|
| Unrecovered grasp miss | 256 / 64 / 26 | 0.477 | 1.374 |
| Tip | 84 / 21 / 11 | 0.635 | 1.153 |
| Off-target drop | 8 / 2 / 2 | 0.936 | 1.504 |
| Unstable placement | 4 / 1 / 1 | 0.311 | 0.346 |

Only the first two subtypes have more than two scenes. These window errors
do not determine whether a classifier detects failure or when it does so.

## P0.4 Results on the same two-second validation windows

All scores are percentages. The current-only head averages the same three
archived seeds. The deterministic clock and majority baseline each have
a single fitted configuration. Every validation endpoint bin occurred in
training.

| Inputs at observation | Macro-F1 | Balanced accuracy | Failure precision | Failure recall |
|---|---:|---:|---:|---:|
| Training majority | 24.85 | 33.33 | 0.00 | 0.00 |
| Elapsed time | 61.19 | 66.89 | 38.30 | 62.78 |
| Current embedding | 78.91 | 80.32 | 59.90 | 65.34 |

Elapsed time gained 36.34 macro-F1 points [30.01, 42.59] over majority.
The current embedding gained **17.73 points [13.16, 22.72]** over
elapsed time. The current head also gained 21.60 failure-precision
points [14.22, 29.14] and 2.56 failure-recall points [−4.78, 10.13].
All reported classification contrasts used 2,000 defined paired draws.
The clock called 577 windows failures, including 221 actual failures and
356 continue windows. Its comparable recall came with more false alarms
on the matched validation cohort.

The prior-proportional pseudocounts affect the estimated probabilities and
their unweighted cross-entropy (0.67735 nats train, 0.67718 validation).
They add an equal constant to all prior-adjusted decision scores and
therefore do not change their ordering. The current classifier and lookup
both use class weighting. Differences describe this protocol on previously
used development scenes. There was no held-out test evaluation.
