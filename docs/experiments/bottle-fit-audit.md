# Fit audit and cross-fitted forecasts

## Frozen protocol

Use [the two-second pilot cohort](bottle-stream-pilot.md) from raw cache v1.
Permute sorted training scene IDs with NumPy default_rng(2026), fit on the
first 600 and tune on 100. Refit on all 700 training scenes (33,043 windows)
and assess once per selected pipeline per seed on 30 previously seen validation
scenes (1,429 windows). No test access. Use fit-only standardization. Primary
metric is window macro-F1. Report failure precision, recall and balanced accuracy.
Compare paired mean changes against direct and global baselines and changes
from cross-fitting with 2,000 shared scene bootstrap draws at seed 2026.
Intervals are exploratory and conditional on these seeds.

Each learned component gets ten fixed trials plus one adaptive size trial
at seed 2026, 20 epochs, AdamW, batch 256, FP32. See stream_tune.candidates.
Anchor lr 0.0003, weight decay 0.01, dropout 0.10, width 128. Vary lr to
0.0001 or 0.001, width to 64 or 256, stronger decay/dropout to 0.1/0.35,
zero dropout, a wider regularized profile, and depth separately. Predictor
MLP and CVAE hidden widths are 4× and 2×. Transformer and MLP predictor
depths are 1/2/4, CVAE decoder follows the depth setting, classifier hidden
depths 1/2/3. Direct Transformer uses one head hidden layer. For guided and
CVAE predictors replace zero-dropout and wider regularized profiles with
0.01× and 0.1× their KL coefficient (1 and 0.01 respectively). If width
256 wins and the width-only doubling reduces both train and tuning losses
at selected epochs, try 384. Otherwise try width 48 or 96 with at least
0.25 dropout. Match budgets per stage. Two-stage models have extra compute.

Choose earliest minimum tuning prediction MSE or maximum classifier macro-F1
and first winning profile on ties. Freeze winning predictor before tuning
its head. Fit a separate true-future teacher on fitting scenes with the anchor
head, selecting its epoch by tuning F1. Use it for distribution diagnostics
and guided KL. Track fit and tuning MSE, oracle KL, disagreement and frozen
classification each epoch. CVAE evaluation forecasts average 16 prior samples,
while its reconstruction objective uses posterior information.

Refit seeds 2026, 2027 and 2028 at locked epoch counts. Compare training the
head on in-sample forecasts with three-fold scene cross-fitting at the same
settings. Cross-fit normalizers, predictors and guided teachers exclude each
held fold. Convert fold forecasts back to physical feature coordinates and
then the full training normalization. Both heads see the same full-fit
validation predictions. Hyperparameters are shared across folds, so this
diagnostic also changes predictor training size. No independent tuning per
fold. Include current-only global and direct spatial classifiers. The
forecast Transformer also sees current spatial features. Other predictors
see current global only. This compares tuned pipelines, not identical capacity.
