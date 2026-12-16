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
