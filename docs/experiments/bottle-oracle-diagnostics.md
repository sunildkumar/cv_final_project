# Two-second oracle interpolation and residual geometry

## P0.1 Oracle interpolation

Use only the matched continuous v1 H40 cohort from the
[fit audit](bottle-fit-audit.md), with 33,043 training windows from 700
scenes and 1,429 validation windows from 30 scenes. Use all three
full-training MLP forecast seeds 2026, 2027 and 2028 and the matching
fixed classifier trained on current and true future. Verify the saved
architecture, normalization, checkpoint identity and replayed endpoint
and validation row identities. Match both the saved forecast MSE and
frozen oracle probabilities or metrics before evaluating interpolation.

For each validation example and seed keep the current input fixed. Replace
the oracle's future input with `(1−alpha) * forecast + alpha * actual` for
alpha from 0.0 to 1.0 inclusive in 0.1 increments. Share the fixed training
normalization used by the classifier. Repeat with copy-current persistence
as the alpha-zero endpoint using the same exact windows. Report per-seed
and equal-seed mean window macro-F1, failure recall, standardized MSE and
raw MSE against actual futures. Primary contrast is forecast-interpolation
minus persistence-interpolation macro-F1 at each alpha. Use whole
validation scenes and 2,000 shared bootstrap draws with NumPy default_rng
seed 2026 for exploratory paired 95% percentile intervals on macro-F1
and failure recall. Report valid draw counts for failure recall if any
draws omit the class. Include true-future and alpha-zero observed
endpoints and retain per-alpha probabilities and metric curves.
Interpolation uses actual future footage, so the curves are oracle
diagnostics with no deployment interpretation.

## P0.2 Residuals in the linear oracle's future subspace

Use the same cohort, seeds, forecasts and readout normalization. Use the
[F2](bottle-weighted.md) fixed linear oracle's future block. Subtract its
mean class row to remove logit shifts common to all classes. Form an
orthonormal basis for its numerical row space via FP64 SVD. Report rank
and the SVD cutoff. Transform residuals into the oracle's standardized
feature coordinates before projection. Define residual as actual future
minus forecast. Use matched actual future minus current as the persistence
control. Align class rows and feature coordinates with checkpoint config
and verify the linear oracle's reference predictions or scores.

For each seed report projected residual energy divided by total residual
energy, per-coordinate projected and full residual MSE, and mean norm of
the corresponding centered linear-logit error. Repeat the projection with
2,000 NumPy default_rng(2026) permutations of the future subspace's
coordinate rows, using the same permutations across seeds and controls.
Keep the subspace rank and loading magnitudes fixed. Report the observed
energy share, the median and 95% permutation range, and the analytical
equal-isotropic reference rank divided by feature dimension. Compare
forecast and persistence energy shares with shared scene-bootstrap
intervals. These are fixed linear readout directions and structured
coordinate controls. Interpret them as residual geometry rather than a
mechanism or broad measure of information loss.

## Run and acceptance

One CPU replay from a clean pinned checkout with CUDA hidden, a fresh
output directory, locked uv and up to two threads. Reuse immutable
checkpoints, labels and cache. No model fitting, GPU, or test scenes.
Verify alpha-zero predictions, the dual alpha-one equality, residual
orthogonality, deterministic permutation draws, exact matched endpoints,
and saved score replay. Preserve machine-readable evidence, complete
reproduction information and an inspected figure.

## P0.1 results

The replay used 1,429 matched validation windows from 30 scenes, including
352 failure windows. The frozen oracle is a paired 2,048→128→3 MLP with
GELU and dropout 0.10 during training. All three saved teachers use epoch
20 and 262,659 parameters. The corresponding residual forecasts use
epoch 15. Fit-audit replay matched the saved standardized errors and true
future scores. The two interpolation paths were identical at alpha 1 for
every validation example and seed.

The separate trained current-only reference from the [fit audit](bottle-fit-audit.md)
scored **78.91% macro-F1**, verified by recomputing the mean from its three
saved probability archives on identical validation rows. Copy-current here
feeds a duplicate current embedding into the frozen current-plus-true-future
teacher. Its **71.86%** macro-F1 at alpha 0 is specific to this input
substitution. The 79.37% forecast score at alpha 0 also uses the frozen
teacher. The separate trained current-only reference is context for the
interpolation and was outside its paired contrasts.

Scores are percentages and differences are percentage points. Each row
averages seeds 2026–2028. Parentheses are pointwise paired 95% scene
bootstrap intervals for MLP-source minus persistence-source macro-F1.
Both MSE columns use the training-normalized units of the frozen teacher.

| True-future fraction | Macro-F1, MLP | Macro-F1, persistence | Paired F1 difference | Failure recall, MLP | Failure recall, persistence | MSE, MLP | MSE, persistence |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 79.37 | 71.86 | +7.51 (+4.39, +10.82) | 60.61 | 53.60 | 0.41448 | 1.13334 |
| 0.1 | 82.25 | 75.52 | +6.73 (+4.07, +9.55) | 65.53 | 61.17 | 0.33573 | 0.91801 |
| 0.2 | 85.00 | 79.06 | +5.94 (+3.42, +8.66) | 70.64 | 67.99 | 0.26527 | 0.72534 |
| 0.3 | 87.88 | 81.52 | +6.35 (+4.08, +8.89) | 76.23 | 72.92 | 0.20310 | 0.55534 |
| 0.4 | 89.73 | 84.94 | +4.79 (+2.85, +6.99) | 79.73 | 78.88 | 0.14921 | 0.40800 |
| 0.5 | 91.32 | 87.69 | +3.63 (+2.08, +5.36) | 83.62 | 81.72 | 0.10362 | 0.28334 |
| 0.6 | 92.34 | 90.03 | +2.31 (+0.94, +3.83) | 86.46 | 84.56 | 0.06632 | 0.18133 |
| 0.7 | 92.76 | 91.59 | +1.17 (+0.19, +2.26) | 87.31 | 86.27 | 0.03730 | 0.10200 |
| 0.8 | 93.09 | 92.76 | +0.33 (−0.24, +0.91) | 88.73 | 88.07 | 0.01658 | 0.04533 |
| 0.9 | 93.40 | 93.40 | +0.01 (−0.29, +0.30) | 89.20 | 89.49 | 0.00414 | 0.01133 |
| 1.0 | 93.77 | 93.77 | 0.00 (0.00, 0.00) | 90.44 | 90.44 | 0.00000 | 0.00000 |

Failure-recall contrasts include zero at every alpha. All 2,000 paired
draws contained failures. At alpha 0, raw embedding MSE was 0.01294 for
the forecast and 0.03704 for persistence. At every alpha, blend distance
scales as `(1 − alpha)^2` times the initial MSE. The saved JSON includes
the complete raw and standardized curves and failure recall contrasts.

The same-alpha comparison injects the same fraction of actual future into
both arms and leaves them at different distances from the target. In an
exploratory nearest-grid comparison, MLP at alpha 0 and persistence at
alpha 0.4 have similar mean standardized MSE (0.41448 and 0.40800) and
different macro-F1 (79.37% and 84.94%). This suggests that error geometry
also matters for this teacher. The comparison uses actual future content
and has no paired equal-MSE inference.

## P0.2 results

The F2 oracle is a separate three-logit linear classifier. FP64 class
centering yields rank 2 for every seed. The SVD cutoff was
`max(matrix.shape) * eps(float64) * largest_singular_value`, approximately
3.74–3.79 × 10⁻¹³. The centered residual projected onto the two directions
was orthogonal to the remaining residual within floating-point precision.

| Equal-seed mean | Forecast | Persistence | Persistence minus forecast (95% paired scene interval) |
| --- | ---: | ---: | ---: |
| Full standardized residual MSE per coordinate | 0.41448 | 1.13334 | 0.71886 (0.65647, 0.78548) |
| Projected residual MSE per oracle axis | 1.30080 | 10.26455 | 8.96375 (7.89962, 9.93993) |
| Share of total residual energy in oracle directions | 0.613% | 1.769% | 1.156 points (1.039, 1.269) |
| Mean centered logit-error L2 norm | 1.94876 | 4.86513 | — |

The forecast reduced total standardized MSE by 63.4% and projected MSE
by 87.3%. Forecast energy share still exceeded the permutation range in
every seed. Forecast permutation medians were 0.188–0.189% and all 95%
upper endpoints were at most 0.302%. Persistence permutation medians were
0.183–0.184% with all upper endpoints at most 0.354%. The analytical
rank-over-dimension reference is 0.1953%. Both residuals concentrate
energy in the oracle directions relative to these controls, and the
forecast leaves less absolute error there than persistence. These results
describe two linear directions fitted on the same task. Coordinate
permutation preserves loading magnitudes but changes embedding covariance
alignment. It does not establish how information lost in nonlinear
readouts is distributed.

## Reproduction and evidence

Run revision `93c070126e56e6848a4718afa5e5ac4dec8cf723` on Bumbershoot2 CPU.
The frozen fit-audit source was
`c985a2fdf16d04d9517d74b2c2ad97a330626d1c` and the F2 source was
`123f28d824445110ed026f430a32fe90b02b7b7a`. No models were trained or
selected in the diagnostic. Validation evidence conditions on both
sources and the previously studied development split.

```bash
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=''
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-lightning-cu128"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
"$uv" run --project training --locked --no-sync python -u -m cv_final_project.bottle_oracle_diagnostics \
  "$HOME/cv-bottle-stream-pilot/outputs/pilot" \
  "$HOME/cv-bottle-raw-cache/outputs/v1/pooled" \
  "$HOME/cv-bottle-raw-events/outputs/events.json" \
  "$HOME/cv-bottle-fit-audit/outputs/mlp-build" \
  "$HOME/cv-bottle-weighted-123f28/outputs/weighted" "$OUT"
```

Set `OUT` to an uncreated directory. Raw outputs are at
`~/cv-bottle-oracle-diagnostics-93c0701/outputs` on Bumbershoot2.
The JSON records the source and input hashes, checkpoint settings,
per-seed and paired metrics. The NPZ stores validation row IDs, saved
probabilities, bases, scene draws, permutation indices and null shares.
An independent CPU replay recomputed all 66 seed/arm/alpha macro-F1 and
recall pairs, verified exact alpha-one predictions, both sets of 2,000
draws, six projection-energy identities, and all null percentile ranges.
The first independent check used zero absolute tolerance on a basis
orthogonality calculation and flagged a 3.33 × 10⁻¹⁶ floating-point
difference. It passed with the production verification tolerance of
10⁻¹². Three focused CPU tests passed. The local full suite returned
640 passed and 9 skipped.

With `results.json` copied locally and the plot script from this branch:

```bash
uv run --no-project --with matplotlib==3.11.2 python scripts/plot-bottle-oracle-diagnostics.py \
  outputs/bottle-oracle-diagnostics/results.json outputs/bottle-oracle-diagnostics/oracle-diagnostics.png
```
