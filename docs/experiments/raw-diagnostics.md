# Does retaining patch tokens help 3.2-second breakdown forecasts?

## First-round plan before fitting

Use moderate Task 3 only, with the frozen scene split and provisional
Gemini onset annotations from the [forecast sweep](task3-horizons.md).
The pooled control receives the average of exactly the tokens used by
the raw model. Compare its capacity-matched classifier with a learned
CLS readout over raw tokens. The third arm adds residual prediction of
the token grid four clips ahead to the raw classifier. Only that auxiliary
target may use future video during training. All inference inputs end at
the observation cutoff.

Hold seed 2026, effective batch size 64 (eight accumulated microbatches
of eight), maximum 40 epochs and patience 8 fixed. Choose the first maximum
strictly pre-onset validation AP separately per arm, including successful
episodes as negatives. Overall AP is a secondary diagnostic. Repeated validation inspection and earlier use of
these scenes make these exploratory comparisons. Hold test scoring until
validation diagnostics are reviewed. No hyperparameter search in round one.

First run a separate train-only memorization check on 64 examples for
30 epochs per arm. Its purpose is to catch inability to fit a tiny sample.
It provides no estimate of generalization. Any necessary memory adjustment
must be documented and applied consistently before production fitting.

Primary contrasts are raw minus pooled and auxiliary minus raw. Bootstrap
validation scenes jointly across arms with replacement 2,000 times using
seed 2026. Recompute AP with all clips from every sampled scene. Report
percentile ranges conditional on selected checkpoints. These intervals
omit training-seed and checkpoint-selection variability.

## Interpretation rules

- Inspect train and validation in evaluation mode with the same checkpoint
  and metrics. Compare classification BCE separately from the auxiliary
  term. Report both pooled and pre-onset ranking because overall scores
  can reward recognition after a breakdown has already happened.
- Sustained improvement on train alongside worsening validation loss or
  ranking supports overfitting. A single noisy AP maximum is weak evidence.
  BCE can worsen from miscalibration even when ranking holds steady.
- Poor tiny-set fit motivates checking optimization and wiring first.
  Small train/validation gaps alone cannot distinguish underfitting,
  annotation ambiguity and limits of the available visual evidence.
- Compare token prediction error against copying the current token grid.
  Inspect the weighted auxiliary gradient norm relative to classification
  and their cosine on shared parameters. Better token prediction need
  not improve classification.
- Additional independent scenes are most plausible when train performance
  substantially exceeds validation and the effect is consistent across
  metrics. Only a controlled learning curve directly measures the benefit.

## Training-only qualification

At revision `5517ade` on Bumbershoot2 GPU 1 (RTX 4090), sample 32
pre-onset positives and 32 negatives from successful episodes, without
replacement, seed 2026. The input manifest covers the first ten training
scenes (50 rollouts), SHA-256
`b2ed33b640da42ede5688ee373794a07bcadcf7fa47a310c1d3478e6066ad557`.
Each arm sees the same 64 clips and makes one optimizer update per epoch.
The table reports the final epoch, with unweighted binary cross-entropy
(BCE). No validation or test examples enter these fits.

| Arm and W&B | AP after 30 updates | BCE |
|---|---:|---:|
| [Pooled](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/dz2sa50q) | 0.9934 | 0.1284 |
| [Raw](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/onwvh21m) | 0.9818 | 0.3140 |
| [Auxiliary](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/3w0mhc7i) | 0.9806 | 0.3390 |

All three learn the subset. None reaches perfect ranking. Both token
arms show BCE fluctuations over only 30 updates. At the last epoch the
auxiliary prediction reduces MSE by 2.1% versus copying the current grid.
On the fixed eight-clip probe, the weighted auxiliary gradient norm on
the first shared block is 0.0065 times the classification norm. This
probe describes one minibatch and changes as classification loss falls.

A separate four-epoch throughput check changed the microbatch to 32
while retaining an effective batch of 64. Median training clips per second
over epochs 2–4 changed from 130.1 to 119.0 for raw and 72.8 to 75.9 for
auxiliary. Peak allocated memory rose from 2.14 to 6.80 GiB and from
2.35 to 7.89 GiB respectively. Keep microbatch eight. These short warm
runs exclude evaluation and cannot predict sustained NFS throughput.

## Reproduction

Use the shared Bumbershoot checkout `~/cv-task3-token-training` and
[training protocol](raw-token-forecast.md). The model runs use the locked
cu128 training environment. Obtain a GPU lease, set CUDA_VISIBLE_DEVICES
to the leased UUID and supply the existing W&B environment file. At the
qualification revision run the following once per arm. For the throughput
comparison repeat only raw and aux with 32, four epochs and a distinct
`outputs/throughput32/ARM` directory.

```sh
tokens=~/cv-task3-tokens/outputs/production
labels=~/cv-task3-moderate/outputs/annotations/labels.jsonl
pooled=~/cv-task3-moderate-cache/outputs/production/vjepa/manifest.jsonl
runs=~/cv-task3-token-training/outputs
for arm in raw aux pooled; do
  uv run --project training --locked --no-sync --env-file ~/cv_final_project/.env python -m cv_final_project.raw_train fit --arm "$arm" --manifest "$tokens/qualification.jsonl" --labels "$labels" --output "$runs/tiny/$arm" --batch-size 8 --device gpu --wandb online --workers 0 --lr .0001 --coefficient 1 --patience 8 --tiny --epochs 30
done
```

From the diagnostics branch, reproduce the independent checks and figures
on CPU using the same paths or local copies of manifests, labels and run
metadata. The script reads prediction exports and does not load checkpoints.

```sh
audit() { uv run --locked --with matplotlib==3.11.2 python -m cv_final_project.raw_diagnostics "$@"; }
audit "$runs/tiny" "$tokens/qualification.jsonl" "$pooled" "$labels" outputs/raw-diagnostics/tiny --tiny
audit "$runs/production" "$tokens/manifest.jsonl" "$pooled" "$labels" outputs/raw-diagnostics/production
```

### Production fitting

Use revision `a196afe` with the paths above. The raw and auxiliary arms
ran on separate RTX 4090 devices on Bumbershoot2. The pooled arm ran on
an RTX 3090 on Bumbershoot1. Both hosts verified the 812 eligible files
(91,205,244,416 bytes) before fitting. On Bumbershoot2 run the first
stage command. On Bumbershoot1 run the second to save the exact means.
Run each fit on its leased device.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 WANDB_ENTITY=cv-final-project
trainpy() { uv run --project training --locked --no-sync --env-file ~/cv_final_project/.env python -m "cv_final_project.$1" "${@:2}"; }
trainpy raw_stage --manifest "$tokens/manifest.jsonl" --labels "$labels"
trainpy raw_stage --manifest "$tokens/manifest.jsonl" --labels "$labels" --output "$runs/pooled-train-val.npz"
fit() {
  local arm=$1
  shift
  trainpy raw_train fit --arm "$arm" --manifest "$tokens/manifest.jsonl" --labels "$labels" --output "$runs/production/$arm" --batch-size 8 --device gpu --wandb online --workers 2 --lr .0001 --coefficient 1 --patience 8 --epochs 40 "$@"
}
fit raw
fit aux
fit pooled --pooled-cache "$runs/pooled-train-val.npz"
```
