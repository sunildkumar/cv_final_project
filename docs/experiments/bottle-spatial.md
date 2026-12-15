# Forecasting a spatial grid

## Question

Does forecasting the full 4×4 future grid retain more useful streaming event
information than pooling the forecast to a global embedding? Compare the
future grid with a duplicate current grid and the actual future grid using
identical classifier architectures and fitting budgets. The relevant
benchmark for global forecasts is the [fit audit](bottle-fit-audit.md).
Architectural differences between the grid and global pipelines prevent
attributing cross-study score changes solely to representation granularity.

## Frozen protocol

Use the released [continuous v1 cache](bottle-continuous-cache.md) and the
same labels, exact 40-frame (2-second) offset and rows as the two-second
fit audit. Use the published pooled index and 4×4 payload, with 16 cells and
1,024 feature channels per clip. Fit on 33,043 windows from 700 training
scenes and assess on 1,429 matched windows from the 30 previously assessed
validation scenes. The input label archive and pooled index hashes and
window and scene counts must match the fit audit. All three arms share
row order and eligibility. Keep the test split sealed.

Normalize each cell and channel with mean and population standard deviation
from current windows in the training split. Use that same normalization for
future grids. Predict a residual for each of 16 cell embeddings. The forecaster
projects each cell to width 128, adds a learned position, processes two
four-head Transformer encoder blocks with feed-forward width 512, and uses
a layer-normalized linear residual readout. Zero initialization of the
readout makes the initial prediction copy the current grid. Fit standardized
cell-and-channel MSE; measure validation MSE and compare with copying the
current grid.

Freeze the fitted forecaster. Train three separate classifiers: current
plus duplicate current, current plus predicted future, and current plus
true future. In each arm concatenate the two aligned features per cell,
project to 64 channels, add learned spatial positions and apply GELU. Flatten
in grid order and use a 64-unit nonlinear hidden layer before three logits.
The heads share initialization, shuffle schedule, loss and budget within
each seed. Use inverse-frequency training class weights for cross-entropy.

Run seeds 2026, 2027 and 2028. Use FP32, batch 256, AdamW at learning rate
0.0003 and weight decay 0.1, and dropout 0.35 for both model stages. Fit
the predictor for 15 epochs and each head for eight epochs, with no early
stopping or validation-based selection. Predicted inputs for training the
head are in-sample forecasts. Record train and validation losses and metrics
each epoch. Comparisons may reflect adaptation to the quality of in-sample
forecasts as well as the forecast's spatial information.

The primary metric is window macro-F1. Report balanced accuracy and failure
precision and recall. Compare paired mean seed macro-F1 differences with
scene-clustered 95% bootstrap intervals using 2,000 shared draws at seed 2026.
The assessment is exploratory because prior studies have already measured
these scenes. The actual future grid uses future footage and serves as an
oracle diagnostic.

## Reproduction

Run the admitted [diagnostic worker](../../scripts/bottle-diagnostic-worker.sh)
from a clean source checkout on bumbershoot2, GPU index 1. Use a new stage
directory and supply that GPU's current UUID. The worker pins the training
dependency lock, confirms source and device, acquires the existing GPU
leases, sources the root W&B environment and checks the qualification proof
before a build.

```bash
set -e
source_id=$(git rev-parse HEAD)
uuid=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
bash scripts/bottle-diagnostic-worker.sh "$stage" spatial "$source_id" 1 "$uuid" qualify none
proof=$(sha256sum "$stage/spatial-qualify/proof.json" | cut -d' ' -f1)
bash scripts/bottle-diagnostic-worker.sh "$stage" spatial "$source_id" 1 "$uuid" build "$proof"
```

Qualification uses the full matched cohort for one predictor epoch and one
epoch per head at seed 2026. It checks initial grid copying, finite parameter
updates and losses, nonidentity fitted forecasts, probability validity and
peak GPU allocation and reservation below 20 GiB. The build writes
`norm.pt`, `s2026.pt` and equivalent checkpoints for each seed, `s2026.npz`
and equivalent validation files with row, scene, target and all three sets
of class probabilities, and `results.json` with epoch histories, hardware
memory measurements and the W&B run URL.

## Results

GPU qualification and assessment pending.
