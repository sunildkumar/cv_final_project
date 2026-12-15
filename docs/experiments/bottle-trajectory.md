# Bottle embedding trajectory

## I8 protocol

Show how one real validation bottle rollout moves through global embedding space, and where a fitted model places the corresponding two-second futures. Reuse the fixed fit-audit cohort and the seed 2026 shallow residual MLP checkpoint. Use the first failure in lexicographic validation scene order with at least 10 matched windows. Fix eligibility and select the scene from cohort metadata before projecting any points. Use no test scenes.

Fit a single centered, unwhitened two-component PCA on all current global embeddings in the fit-audit training cohort. Project past, current, observed future, and predicted future embeddings through that same transform. Index observed positions by their encoded temporal endpoint, and plot each prediction at its target time, two seconds after its origin. Deduplicate observed frame windows by exact temporal identity. Use chronological direction and sparse time labels to keep the plot legible. Include the explained-variance percentages and identify the validation scene, outcome, model and matched-window count.

Accept I8 when the replay checks cover the split, model checkpoint, matched rollout and horizon, PCA fitting uses training currents only, and the rendered plot makes time direction and corresponding observed and predicted futures legible. Preserve the reproduction commands and identify the source revision and outputs. The visualization describes one selected rollout in a low-dimensional projection.

## C1b follow-up

Full validation-cohort comparison of within- and between-trajectory distances stratified by outcome remains queued. Freeze the temporal alignment, aggregation unit and distance baselines before executing that comparison.

## Evidence and interpretation

The rule selected `goal2-scene-0000-attempt-4`, the first of 19 eligible
validation failures in LIBERO bottle continuous v1. The event inventory
identified a tip confirmed at frame 117 (5.85 s). This is a recorded
simulator rollout. The observed path covers all 17 cached 16-frame clips
ending from 0.75 to 8.75 s at the 20 Hz frame rate, sampled at 0.50 s
intervals. The 11 matched forecast origins span 0.75–5.75 s and the target
times span 2.75–7.75 s. The blue trace includes the observed history before
the first forecast target and the two cached clips after the last target.
The gray connectors pair actual and predicted embeddings at 2.75, 5.25, and
7.75 s. Arrows show increasing endpoint time.

| Check or result | Measured value |
| --- | ---: |
| Training current clips / scenes used for PCA | 33,043 / 700 |
| PC 1 share of training-current variance | 20.92% |
| PC 2 share of training-current variance | 13.36% |
| Checkpoint replay validation MSE per standardized coordinate | 0.41594258 |
| Fit-audit validation MSE per standardized coordinate | 0.41594255 |

The first two PCs retain 34.28% of training-current variance. The orange
trace broadly follows the observed movement toward higher PC 1 values.
It lands lower on PC 2 at 10 of the 11 matching times. The traces nearly meet
around 5.75–6.25 s and separate again at the last matched target. This plot
describes one failure in two projected dimensions, with no estimate of
cohort-level or full-space forecast fidelity. C1b remains queued.

## Reproduction

Replay source `15b7a0c068ecee8f9f9e994c9e0e4089b79de7f8`, Bumbershoot2 CPU.
The [fit audit](bottle-fit-audit.md) source was
`c985a2fdf16d04d9517d74b2c2ad97a330626d1c`. The fixed MLP used seed 2026,
one hidden layer, profile width 128, dropout 0.10, and epoch 15. No models
were fit or checkpoint selections made in this visualization. The replay
matched all 1,429 validation row IDs across 30 development validation
scenes and reproduced the standardized MSE above. It verified the label,
pooled index and global feature digests and reconstructed the released
labels from the event inventory. The selected source video hash and 20 Hz
receipt were also verified directly on the server.

From the pinned checkout on Bumbershoot2, set `OUT` to a fresh path and
use the locked training environment.

```bash
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=''
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-lightning-cu128"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
"$uv" run --project training --locked --no-sync python -u -m cv_final_project.bottle_trajectory \
  "$HOME/cv-bottle-stream-pilot/outputs/pilot" \
  "$HOME/cv-bottle-raw-cache/outputs/v1/pooled" \
  "$HOME/cv-bottle-raw-events/outputs/events.json" \
  "$HOME/cv-bottle-fit-audit/outputs" "$OUT"
```

Raw outputs are `~/cv-bottle-trajectory-15b7a0c/outputs/trajectory.json`
and `pca.npz` on Bumbershoot2. The JSON records the cache, event,
checkpoint, normalization and video digests, row IDs, clip endpoints,
projected coordinates and replay metrics. The NumPy archive preserves the
PCA center and loadings. The video is
`~/cv-bottle-data/outputs/production/scene-0000/attempt-4/full.mp4`.
With the JSON copied locally and the plotting script from this branch,
generate the PNG with:

```bash
uv run --no-project --with matplotlib==3.11.2 python scripts/plot-bottle-trajectory.py \
  outputs/bottle-trajectory/trajectory.json outputs/bottle-trajectory/trajectory.png
```
