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

## Validation results

Source `4bab4cd30af34d7751cd0889ad6e3a3ac99584bd`, Bumbershoot2 RTX 4090.
The 15 fits, checks and W&B records are under
`/millcreek/home/sunil/cv-bottle-horizon-4bab4c/outputs`. See
`horizon-build/summary.json` for per-seed confusion matrices, bootstrap
support and replay. The same three seeds at two seconds reproduced all
1,429 current and forecast argmax decisions per seed. The maximum
probability differences were 2.12e-6 and 2.34e-5 respectively.

Macro-F1 is a percentage. Differences are paired percentage points versus
current with 95% scene intervals. Run links are ordered 2026, 2027, 2028.

| Seconds | Train / validation windows | Current | Forecast | Actual future | Forecast difference [95%] | W&B |
|---|---:|---:|---:|---:|---:|---|
| 0.5 | 33,727 / 1,444 | 79.06 | 77.94 | 85.19 | -1.12 [-3.00, +0.80] | [2026](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/561d5vqu) [2027](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/zj6uealr) [2028](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/7jq4yixn) |
| 1 | 33,499 / 1,439 | 81.46 | 80.60 | 92.14 | -0.86 [-1.79, +0.03] | [2026](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/f6wf91l5) [2027](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/ztwzld69) [2028](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/1l56quqz) |
| 2 | 33,043 / 1,429 | 78.91 | 79.49 | 93.77 | +0.58 [-0.78, +2.05] | [2026](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/2u12b4vq) [2027](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/1fuqah00) [2028](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/75wwh3mc) |
| 3 | 30,496 / 1,312 | 73.61 | 73.69 | 92.91 | +0.07 [-1.33, +1.66] | [2026](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/tufilpsn) [2027](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/ky0kfqzt) [2028](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/gplo4fg5) |
| 4 | 27,476 / 1,161 | 71.63 | 70.63 | 92.33 | -1.00 [-2.71, +0.71] | [2026](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/qyn6y055) [2027](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/rov7xbr1) [2028](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/rqgfnwcb) |

None of the five forecast differences exclude zero. Actual future features
help at every horizon. At four seconds, failure prevalence reaches 474 of
1,161 compared with 88 of 1,444 at half a second. Longer horizons exclude
some known outcomes that lack future footage. A fixed-horizon label means
the event occurs somewhere within that interval. A positive prediction
does not establish a full horizon of warning.

## Failure subtypes

Window recall in percent. Each cell lists current / forecast / actual
future. All horizons have 64 missed grasp episodes in 26 scenes, 21 tip
episodes in 11 scenes, two drops and one unstable placement. The last two
categories are descriptive only. Precision covers all failure calls.

| Seconds | Miss | Tip | Drop | Unstable | Failure precision |
|---|---:|---:|---:|---:|---:|
| 0.5 | 93.8 / 96.9 / 97.4 | 63.5 / 73.0 / 81.0 | 100.0 / 100.0 / 83.3 | 0.0 / 0.0 / 0.0 | 52.6 / 49.3 / 70.8 |
| 1.0 | 88.5 / 87.5 / 96.6 | 60.3 / 66.7 / 80.2 | 100.0 / 100.0 / 100.0 | 0.0 / 0.0 / 0.0 | 51.2 / 48.4 / 83.8 |
| 2.0 | 75.0 / 81.1 / 95.4 | 37.3 / 35.7 / 78.6 | 83.3 / 100.0 / 100.0 | 0.0 / 0.0 / 0.0 | 59.9 / 58.7 / 91.0 |
| 3.0 | 72.2 / 74.6 / 98.2 | 35.7 / 36.8 / 82.1 | 58.3 / 86.1 / 80.6 | 0.0 / 0.0 / 0.0 | 65.3 / 63.6 / 93.0 |
| 4.0 | 75.1 / 73.6 / 99.1 | 34.5 / 34.0 / 82.4 | 64.6 / 68.8 / 83.3 | 0.0 / 0.0 / 0.0 | 68.8 / 67.2 / 94.3 |

At two seconds, adding predicted features increased miss recall by 6.12
points (paired interval 2.97 to 9.78), while tip recall fell 1.59 points
(−12.78 to +7.69). At half a second, tip recall rose 9.52 points
(1.59 to 23.53). These exploratory comparisons involve multiple horizons
and subtypes and lower overall failure precision. A follow-up on new
validation scenes should compare recall at matched false alarm rates
before claiming better failure discrimination.
