# Linear-oracle weighting for two-second bottle forecasts

## Frozen protocol

Does emphasizing embedding coordinates associated with the oracle's
classification improve the residual forecaster's downstream macro-F1?
Compare uniform mean squared error with linear-oracle weighting and a
permuted-weight control. The shuffle preserves the magnitude distribution
while breaking the association between each weight and its original
coordinate.

Use the [two-second horizon](bottle-horizons.md) from continuous pooled cache
v1, with 16-frame global FP32 embeddings at 20 Hz, a 10-frame stride and a
40-frame future offset. Use 33,043 matched training windows from 700 scenes
and 1,429 matched validation windows from 30 scenes, with the same known
label and future eligibility rule for all arms. The runner verifies the
event, pooled index and global feature hashes and records the full scene
IDs and development coverage. Validation class counts in continue, fail
and complete order are 849, 352 and 228. No test access. Fit feature
mean and scale on current training embeddings and use the same moments
for both input timestamps.

Fit a linear three-logit classifier on the concatenated standardized
current and actual-future training embeddings. Use the anchor classifier's
inverse-frequency weighted cross entropy, 20 fixed epochs, AdamW,
learning rate 0.0003, weight decay 0.01 and batch size 256. The linear
layer uses one bias per class and no dropout. Keep this model fixed
throughout forecast fitting. For each future coordinate, subtract the
mean coefficient across the three logits, then take the Euclidean norm of
the three centered coefficients. Divide each magnitude by the average of
the 1,024 magnitudes. Centering removes common additive effects on the
logits. These weights reflect the fitted linear classifier in standardized
coordinates. Correlations between embedding dimensions and the linear
model's fit limit their interpretation.

| Objective | Coordinate weights |
| --- | --- |
| Uniform | One for every coordinate. |
| Shuffled | The oracle weight vector permuted using a CPU Torch generator initialized with the fit seed. |
| Weighted | The oracle weights in their original coordinate order. |

Train each matched predictor independently with its own weighted mean
squared error, using the [fit audit](bottle-fit-audit.md) residual MLP trial
8 and exactly 15 epochs. Fit a fresh paired classifier with trial 5 settings
and exactly 19 epochs on the same full-training predictor's forecasts.
Both components use batch 256, learning rate 0.0003 and AdamW. The predictor
has a single 512-unit GELU hidden layer, dropout 0.10 and weight decay 0.01.
The classifier has a single 128-unit GELU hidden layer, dropout 0.35, weight
decay 0.10 and inverse-frequency cross entropy. Each seed (2026, 2027, 2028)
initializes matched predictors and matched classifiers identically across arms.
The seed also controls batch order and dropout. Validation metrics do not
select checkpoints.

The primary endpoint is three-class validation window macro-F1. Compare
weighted minus uniform and weighted minus shuffled with paired 95%
percentile intervals from 2,000 scene bootstrap draws at seed 2026,
sharing each draw across all arms and seeds before averaging seed scores.
Report per-seed results and sample standard deviation. Give the linear
oracle's true-future validation scores and each forecaster's ordinary and
oracle-coordinate-weighted validation MSE, measured per standardized
coordinate. These intervals condition on the fitted seeds and development
validation scenes. A change in this window-level diagnostic does not
measure warning duration or intervention outcomes.

## Reproduction

Use the pinned training environment and a private W&B API key sourced
from the ignored root `.env`. Each seed creates an independent W&B run
in `cv-final-project/libero-forecasting` and needs a fresh output directory.
Run with CUDA hidden and four CPU threads in the shared training environment.

```bash
set -a
source ~/cv_final_project/.env
set +a
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-lightning-cu128"
export WANDB_ENTITY=cv-final-project WANDB_DISABLE_CODE=true WANDB_CONSOLE=off
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
run() { "$uv" run --project training --locked --no-sync python -u "$@"; }
pooled=/millcreek/home/sunil/cv-bottle-raw-cache/outputs/v1/pooled
events=/millcreek/home/sunil/cv-bottle-raw-events/outputs/events.json
root=outputs/weighted
for seed in 2026 2027 2028; do
    run -m cv_final_project.bottle_weighted "$pooled" "$events" "$root/seed$seed" --seed "$seed"
done
run -m cv_final_project.bottle_weighted summarize "$root" > "$root/summary.json"
```

Checkpoints, coordinate weights and permutation, feature normalization,
training and validation histories, and matched validation probabilities are
stored in each run directory. The summary checks membership across seeds
and verifies that macro-F1 recomputed from the saved probabilities matches
the logged validation result.

## Results

The three runs finished on Floodcity CPU at source
`123f28d824445110ed026f430a32fe90b02b7b7a` with PyTorch 2.11.0+cu128.
The exact entry point was
`scripts/bottle-weighted-worker.sh 123f28d824445110ed026f430a32fe90b02b7b7a`
from `~/cv-bottle-weighted-123f28`. Raw outputs and exit receipt are under
`~/cv-bottle-weighted-123f28/outputs/weighted` on Floodcity. The validation
predictions, weight vectors and summary are also available in
`outputs/diagnostics/weighted` in the local reporting checkout.

All rows below use 1,429 matched development validation windows from 30
scenes, including 352 failure windows. Macro-F1, balanced accuracy, and
failure recall are percentages. The standard deviation is in percentage
points across the three seed scores.

| Pipeline | Seed 2026 | Seed 2027 | Seed 2028 | Mean F1 | Seed SD | Balanced accuracy | Failure recall | Ordinary MSE | Oracle-weighted MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear oracle, actual future input | 90.18 | 91.05 | 90.09 | 90.44 | 0.53 | 92.84 | 89.02 | — | — |
| Uniform | 78.67 | 78.91 | 79.77 | 79.12 | 0.58 | 80.96 | 69.32 | 0.41228 | 0.41858 |
| Shuffled | 79.04 | 79.04 | 80.04 | 79.37 | 0.58 | 81.10 | 69.03 | 0.41224 | 0.41861 |
| Oracle-weighted | 79.26 | 79.45 | 79.61 | 79.44 | 0.18 | 81.21 | 69.70 | 0.41223 | 0.41784 |

| Paired comparison | Macro-F1 change (points) | 95% scene-bootstrap interval (points) |
| --- | ---: | ---: |
| Weighted minus uniform | +0.323 | +0.013 to +0.640 |
| Weighted minus shuffled | +0.067 | −0.379 to +0.478 |

The oracle-weighted loss reduced its own validation reconstruction metric
by 0.00075 versus uniform. The small macro-F1 gain over uniform had a
scene-bootstrap interval narrowly above zero. The comparison with shuffled
weights includes zero, so these results do not establish a benefit from
placing the weights on their oracle-selected coordinates.

Local replay recovered the saved scores and intervals from the probability
archives, matched every membership field against the corresponding
two-second horizon validation archive, and verified that the shuffled
vector is an exact permutation of the importance vector with unit mean.
The CPU uniform predictions agreed with the historical GPU horizon
forecast on 91.39–93.35% of windows across seeds. Use the matched controls
within this CPU experiment for the loss comparison.

Training and validation curves are available by seed.
[2026](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/f2yxlzwt) ·
[2027](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/30dwna7k) ·
[2028](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/ua91tr0v)
