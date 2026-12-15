# Forecast horizon and failure subtype ablation

## Frozen protocol

How do actual-future and forecast classifiers compare with current only as
the event horizon changes? How often does each classifier recognize the four
first-terminal failure subtypes? Refit three pipelines at each of 10, 20, 40,
60 and 80 frames (0.5, 1, 2, 3 and 4 seconds at 20 Hz) and seeds 2026, 2027
and 2028. Reserve no new tuning trials or checkpoint choices. Use the
[continuous v1 development cache](bottle-continuous-cache.md), global pooled
FP32 embeddings of 16-frame clips on the existing 10-frame stride, and the
[two-second streaming label rules](bottle-stream-pilot.md). At 0.5 s the
current and actual-future clips overlap by six frames.

Use the fixed event inventory and 700 train and 30 validation scenes from
the two-second audit. The runner records all scene IDs and verifies the event,
pooled index and global feature SHA-256 digests. It rebuilds targets with
`build_labels` and requires a known class and the exact future endpoint for
every arm. Reuse training current feature statistics to normalize both
timestamps. Each horizon has its own cohort and class balance. Record
coverage for matched, missing-future and unknown windows by split, outcome
and class. The two-second membership check expects 33,043 training and
1,429 validation windows, including 8,766 and 352 failure windows. Do not
access test data.

Freeze the [two-second audit](bottle-fit-audit.md) refit schedules, FP32,
AdamW, learning rate 0.0003 and batch size 256. Use inverse-training-frequency
cross entropy for classifiers. The forecaster minimizes standardized future
embedding MSE.

| Pipeline | Inputs at validation | Locked training settings |
| --- | --- | --- |
| Current | Current | Head trial 4, epoch 19. One 256-unit GELU layer, dropout 0.10, weight decay 0.01. |
| Oracle | Current and actual future | Teacher anchor, epoch 20. One 128-unit GELU layer, dropout 0.10, weight decay 0.01. |
| Residual MLP forecast | Current and its predicted future | Predictor trial 8, epoch 15. One 512-unit GELU layer, dropout 0.10, weight decay 0.01. Head trial 5, epoch 19. One 128-unit GELU layer, dropout 0.35, weight decay 0.10. |

Refit all learned components on each horizon's eligible training windows.
Train the forecast head on predictions from its full-fit predictor, matching
the audit's standard refit. The predictor and the oracle each receive actual
future features as training targets or inputs, respectively. The forecast
head receives only predictions of the future during training and evaluation.
Validation losses and metrics do not select checkpoints. Replicate the
two-second standard audit fits and compare actual scores, membership and
predictions against the archived runs. Hardware changes can affect numerical
replay even with matched configuration and seed.

The primary metric is validation window macro-F1 over continue, fail and
complete. Report per-seed results, mean, seed sample standard deviation and
paired differences, with balanced accuracy, confusion matrices and class
precision and recall available in the summary. Compare oracle minus current,
forecast minus current and forecast minus oracle within each horizon. Compute
percentile 95% intervals with 2,000 draws of validation scenes with replacement,
using seed 2026. Include all scoreable windows from each selected scene and
use the same draw for every arm and fitted seed within a horizon. The seed
mean describes these three fitted seeds. The bootstrap only resamples scenes.

On target-fail windows, group by the event that wins the first-terminal
rule, in unrecovered-miss, tip, off-target-drop and unstable-placement order.
Report how often each model's largest probability is assigned to fail,
plus window, episode and scene support. The output retains counts per seed
and paired scene intervals. Draws that contain no positive window for a rare
subtype are omitted for that subtype and the summary gives the number of
defined draws. Missing support gives an undefined recall and interval.
Subtype recall measures detection among positive windows. It gives no
estimate of warning lead time, alarms per episode, or subtype identification
by the model. Longer horizons change the available windows and label
prevalence. Differences across horizons can reflect these cohort and task
changes as well as forecast difficulty. Intervals are exploratory with no
multiple-comparison correction. The development validation scenes were
already used in the prior study.

## Reproduction

Use the pinned training environment from the [fit audit worker](../../scripts/stream-tune-worker.sh).
Load the private W&B key from the ignored project `.env`. The runner uses
`cv-final-project/libero-forecasting`, records the source revision, device,
data hashes, split IDs and full fitting settings, and prints the run URL.
CUDA expects a single admitted visible GPU. The default device is CPU.
Each combination writes to a new directory with the form
`h<frames>-seed<seed>`. Launch combinations independently under the
project's host and device admission procedures.

```bash
set -a
source ~/cv_final_project/.env
set +a
export PYTHONPATH="$PWD/src" WANDB_ENTITY=cv-final-project WANDB_DISABLE_CODE=true WANDB_CONSOLE=off
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-lightning-cu128"
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
run() { "$uv" run --project training --locked --no-sync python -u "$@"; }
pooled=/millcreek/home/sunil/cv-bottle-raw-cache/outputs/v1/pooled
events=/millcreek/home/sunil/cv-bottle-raw-events/outputs/events.json
prior=/millcreek/home/sunil/cv-bottle-fit-audit/outputs
root=outputs/bottle-horizons
h=40
seed=2026
run scripts/bottle-horizons.py "$pooled" "$events" "$root/h$h-seed$seed" \
    --horizon "$h" --seed "$seed" --device cuda \
    --reference "$prior/current-build" "$prior/mlp-build"
```

Repeat for each combination. Use `--reference` only at 40 frames. The
per-run directory contains the normalized feature moments, fixed
checkpoints, epoch histories, a coverage audit, and an NPZ of matched row
IDs, scene IDs, episode indices, clip endpoints, targets, terminal frames
and probabilities for all three arms.

```bash
run scripts/summarize-bottle-horizons.py "$root" > "$root/summary.json"
uv run --no-project --with matplotlib==3.11.2 python scripts/plot-bottle-horizons.py \
    "$root/summary.json" "$root/horizons.png"
```
