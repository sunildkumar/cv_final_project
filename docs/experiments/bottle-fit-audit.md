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

## Does guidance preserve useful information?

The guide is a frozen MLP with 128 hidden units, GELU and dropout 0.1 during
its own training. It sees the current and actual future global embeddings,
each 1,024-dimensional, and learns continue, fail and complete with inverse
frequency weighted cross entropy. During predictor training it runs in eval
mode twice. The predictor minimizes standardized embedding MSE plus β times
KL from the guide's true-future probabilities to its predicted-future
probabilities. Gradients flow through the second input. A separate classifier
then trains on current and forecast embeddings.

These are post-hoc checkpoint diagnostics on the 100 tuning scenes, seed
2026, with a fixed two-layer 512-unit residual predictor. F1 here uses the
frozen guide. Each column selects its own epoch, shown in parentheses.
Only MSE selected predictors for downstream fitting.

| β | Lowest MSE | Lowest KL in nats | Highest guide macro-F1 | Guide F1 at min MSE |
|---|---:|---:|---:|---:|
| 0 | .4132 (15) | .5040 (10) | 82.06% (14) | 81.77% |
| .01 | .4140 (15) | .4160 (12) | 82.19% (14) | 81.48% |
| .1 | .4201 (20) | .3698 (6) | 81.82% (20) | 81.82% |
| 1 | .4640 (19) | .3531 (6) | 81.07% (8) | 80.58% |
| 1, dropout .35 and decay .1 | .4898 (19) | .3596 (12) | 81.02% (13) | 80.24% |

At β=1, training KL fell from .195 at epoch 6 to .071 at epoch 20 while
tuning KL rose from .353 to .490. The gap is evidence of overfitting.
The epoch-20 F1 comparison overstated the cost of strong guidance.
Matching class probabilities more closely can change confidence without
changing the winning class. These results do not establish why any individual
prediction changed. The regularized trial delayed the KL minimum but gave
no clear F1 advantage. We did not refit downstream heads at alternate epochs.

## Reproduction

Source `c985a2fdf16d04d9517d74b2c2ad97a330626d1c` on both hosts.
Raw evidence is in `/millcreek/home/sunil/cv-bottle-fit-audit/outputs`.
Each method has a qualification and build directory with device identity,
source, timestamps and exit status. Build directories contain config, selection,
epoch histories, weights and validation probabilities. PyTorch 2.11.0+cu128.
See the worker for the locked uv environment, W&B setup, host GPU locks
and exact pilot and cache paths. The data loader pins label and index hashes.
Use a fresh shared checkout of that revision with an empty outputs directory.
Run on bumbershoot1 (RTX 3090) and bumbershoot2 (RTX 4090) in tmux.

```bash
set -e
source_id=$(git rev-parse HEAD)
run_method() {
    method=$1
    index=$2
    uuid=$(nvidia-smi -i "$index" --query-gpu=uuid --format=csv,noheader)
    bash scripts/stream-tune-worker.sh outputs "$method" "$source_id" "$index" "$uuid" qualify none
    proof=$(sha256sum "outputs/$method-qualify/qualified.json" | cut -d' ' -f1)
    bash scripts/stream-tune-worker.sh outputs "$method" "$source_id" "$index" "$uuid" build "$proof"
}
case $(hostname -s) in
    bumbershoot1) run_method current 0 & run_method mlp 1 & run_method guided 2 & run_method cvae 3 & wait ;;
    bumbershoot2) run_method direct 0 & run_method transformer 1 & wait ;;
esac
```

From the reporting revision, with the complete output directory mounted or
copied locally, run the following to verify predictions and generate fit.png.

```bash
uv run --no-project --with matplotlib==3.11.2 python scripts/summarize-stream-tune.py outputs/tune-check
```

## Capacity and fitting

Each cell is the best inner MSE for that predictor trial, lower is better.
Widths are the profile values before the multipliers above. Depth changes
keep width 128. Guided rows use β=1 unless noted. The adaptive trial can
also change regularization, so it does not isolate width.

| Predictor | Width 64 | 128 | 256 | Depth 1 | Depth 4 | Adaptive width and MSE |
|---|---:|---:|---:|---:|---:|---:|
| MLP | .4208 | .4132 | .4129 | .4049 | .4337 | 48, .4189 |
| Guided | .4841 | .4640 | .4444 | .4488 | .5037 | 48, .4356 (β=.01) |
| CVAE | .4356 | .4193 | .4048 | .4074 | .4534 | 384, .4054 |
| Spatial Transformer | .4262 | .4155 | .4117 | .4139 | .4240 | 48, .4272 |

The unguided MLP selected one hidden layer. CVAE benefited from more width
up to 256, then plateaued within a single seed. The Transformer selected
width 128 with dropout .35 and decay .1. The direct spatial classifier
selected width 128 and two blocks at epoch 8. Its inner macro-F1 at widths
64, 128 and 256 was 82.98%, 83.51% and 82.90%. Capacity alone does not
explain the performance gap. The CVAE and teacher reached the epoch limit,
so their convergence remains unresolved.

Inner classifier diagnostics at the chosen checkpoint follow. Each predictor
and classifier entry gives the trial index in pred.json or head.json followed
by its epoch. The adaptive entry is 10. F1 is in percent.

| Pipeline | Predictor | Classifier | Fit F1 | Tuning F1 | Fit CE | Tuning CE |
|---|---|---|---:|---:|---:|---:|
| Current | — | 4 / 19 | 93.25 | 81.22 | .151 | .423 |
| Direct spatial | — | 0 / 8 | 90.90 | 83.51 | .188 | .350 |
| MLP | 8 / 15 | 5 / 19 | 91.98 | 82.13 | .178 | .391 |
| Guided | 6 / 15 | 4 / 19 | 96.87 | 82.37 | .088 | .512 |
| CVAE | 4 / 20 | 10 / 19 | 92.99 | 82.73 | .157 | .403 |
| Transformer | 5 / 15 | 10 / 19 | 89.83 | 82.43 | .209 | .380 |

The largest classifier gap is 14.50 points for the guided pipeline, even
after reducing β to .01. Across heads, training CE keeps falling after
tuning CE flattens or rises. Selection by F1 tolerates growing confidence
errors. A late F1 maximum does not establish that the probabilities are
well calibrated. The spatial Transformer head selected the adaptive
48-unit, two-hidden-layer variant.

## Outer validation results

Mean over seeds 2026–2028 on the same 1,429 windows and 30 scenes per seed.
These are fresh downstream heads trained on full-fit predictions where applicable.

| Pipeline | Macro-F1 (%) | Balanced accuracy (%) | Failure precision / recall (%) | F1 difference vs current, 95% interval (points) |
|---|---:|---:|---:|---:|
| Current | 78.91 | 80.32 | 59.90 / 65.34 | — |
| Direct spatial | 78.31 | 80.79 | 55.30 / 73.20 | −2.26 to +1.13 |
| MLP forecast | 79.49 | 81.67 | 58.67 / 69.79 | −0.78 to +2.05 |
| Guided forecast | 78.99 | 80.51 | 59.71 / 65.62 | −1.38 to +1.58 |
| CVAE forecast | 79.19 | 81.23 | 58.25 / 68.18 | −1.24 to +1.90 |
| Transformer forecast | 78.83 | 81.14 | 56.40 / 71.12 | −1.61 to +1.47 |

| Pipeline | Standard F1 by seed (%) | Cross-fitted F1 (%) | Cross-fit minus standard 95% interval (points) | Standard vs direct 95% interval (points) |
|---|---|---:|---|---|
| Current | 78.66, 79.14, 78.94 | — | — | — |
| Direct | 77.19, 77.75, 79.99 | — | — | — |
| MLP | 77.80, 79.74, 80.93 | 79.15 | −1.37 to +0.71 | −0.41 to +2.80 |
| Guided | 79.24, 78.62, 79.11 | 79.17 | −1.09 to +1.34 | −1.36 to +2.77 |
| CVAE | 78.88, 78.77, 79.94 | 78.46 | −1.93 to +0.48 | −0.85 to +2.69 |
| Transformer | 78.94, 78.55, 79.00 | 78.32 | −1.54 to +0.49 | −1.09 to +2.10 |

| Forecast | Standardized MSE | Guide KL (nats) | Guide decisions changed (%) | Frozen guide F1 (%) |
|---|---:|---:|---:|---:|
| MLP | .4145 | .5158 | 17.10 | 79.37 |
| Guided | .4266 | .4707 | 17.75 | 79.29 |
| CVAE | .4165 | .5970 | 18.59 | 79.19 |
| Transformer | .4212 | .5218 | 17.35 | 78.87 |

Copying the current embedding gave MSE 1.1333. With actual future
embeddings the guide scored 93.77% macro-F1. All four forecasts reduced
MSE substantially relative to copying, but none showed a reliable downstream
advantage over the current-only classifier. Guidance reduced KL relative
to the selected MLP while changing slightly more decisions. The two selected
predictors differ in depth, so use the matched inner comparisons above to
isolate β. Cross-fitting alone did not close the gap. The observed difference
between true and predicted futures could reflect unpredictable events or
limitations of these models. This comparison cannot distinguish them.
Intervals condition on the selected configurations and seeds and do not
correct for multiple comparisons. No test evaluation.

W&B runs for the full sweeps and refits

[current](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/s0n8r4rq) · [direct](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/59z8welj) · [mlp](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/qrj1da4f) · [guided](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/lv9s53so) · [cvae](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/1yxb2e9n) · [transformer](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/ng7d1g3j)
