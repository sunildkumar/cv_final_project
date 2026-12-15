# Does forecasting future tokens improve early warning?

## Protocol before fitting

Use the moderate [3.2 s forecast](task3-horizons.md), unchanged scene splits,
provisional annotations, observed-only target support including post-onset
examples, and full-active validation sensitivity. No augmentation. The
original test collection has already informed earlier research. Hold this
experiment's test scoring until diagnostic review and explicit release.

Each 16-frame clip provides 2,048 frozen V-JEPA 2 vectors of width 1,024
(8 temporal positions × 16 × 16 spatial positions). Cache in float16 and
retain the original order. No input projection, additional positional
embedding or recurrence. Prepend one learned CLS vector. Use two pre-normalized
self-attention blocks with 16 heads, width 1,024, GELU feed-forward width
4,096 and dropout 0.1. Apply final layer normalization and a linear CLS logit.

| Arm | Trainable parameters | Auxiliary supervision |
|---|---:|---|
| raw | 25,196,545 | None |
| aux | 26,246,145 | Predict the same token index four clips ahead |
| pooled | 25,153,041 | None |

The auxiliary arm adds one shared linear map of the final normalized visual
tokens. Add its output to the observed encoder tokens. Use mean squared
error over available pairs, tokens and channels with coefficient 1.
The pooled control averages the same cached tokens in float32, then applies
two 4,528-wide GELU and dropout layers and a linear logit. It matches
parameter count approximately. It does not match attention compute.

Use seed 2026, shuffled observed clips, microbatch 8, accumulation 8,
AdamW at 0.0001 with 0.01 weight decay, linear warmup over the first 5%
of the maximum optimizer steps then constant rate, norm clipping at 1,
Lightning mixed bfloat16, at most 40 epochs, patience 8. Each observed
class receives half the total BCE weight, divided equally across trajectories
containing it and then across their eligible windows in that class. Use
the first maximum observed validation **pre-onset AP** to select each
checkpoint. Keep all successful observations in that subset. Set the
threshold using at most 5% observed validation successful-rollout alarms.
Do not recalibrate for all active observations.

Check equal shared initialization, epoch shuffle hashes and per-minibatch
RNG state digests across the two token arms. Evaluate train and validation
in evaluation mode after every epoch. Report unweighted BCE, balanced
BCE, auxiliary error, persistence-relative skill, total loss, pooled and
pre-onset AP, successful alarms, timely warnings, and full-active sensitivity.
On one fixed training minibatch measure separate classification and auxiliary
gradient norms and cosine over block one. Its visual states feed the second
CLS update. Final visual outputs do not feed the same layer's CLS.
Record pre-clipping optimization norms, clipping frequency, throughput,
memory and best versus final epoch metrics.

Qualification uses 32 randomly selected pre-onset positive windows and 32
success negatives from the first ten training scenes. Fit for 30 epochs
without early stopping or held-out access. These are memorization checks.

## Qualification results

At 5517ade on BS2 GPU 1 (RTX 4090), all three arms completed 30 updates
on the same 64 training examples. Final AP and unweighted BCE show strong
ranking with incomplete memorization. The 32-positive subset uses observations
before provisional onset whose 3.2 s target is positive. The negatives come
from successful episodes. This deliberately easy subset does not estimate
deployment performance.

| Arm and W&B | Final training AP | BCE | Balanced BCE |
|---|---:|---:|---:|
| [Raw](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/onwvh21m) | .9818 | .3140 | .2391 |
| [Auxiliary](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/3w0mhc7i) | .9806 | .3390 | .2603 |
| [Pooled](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/dz2sa50q) | .9934 | .1284 | .1051 |

The auxiliary arm reached token MSE 7.5544 against persistence 7.7170,
a 2.1% improvement. Despite its larger scalar loss, its final first-block
gradient norm was only 0.0065 times the classification norm on the probe.
The token arms had matching initial shared weights, order and RNG digests.

We repeated the first four updates with microbatch 32 and the same effective
batch size. Median optimization throughput over epochs 2–4 in clips/s was
130.1 versus 119.0 for raw and 72.8 versus 75.9 for auxiliary (8 versus 32).
Peak allocated GPU memory rose from 2.14 to 6.80 GiB and 2.35 to 7.89 GiB
respectively. We retained microbatch 8 for all production arms.
The [raw](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/u8e4jkcc)
and [auxiliary](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/t7sepgry)
throughput checks used the same small subset. This short comparison excludes
evaluation and does not measure sustained production I/O.

## Single-seed validation results

At a196afe, seed 2026, 667 eligible training episodes yielded 15,166 observed windows. Across 145 validation episodes (30 scenes, 101 timed failures, 44 successes), 3,331 windows had observed targets. The primary subset contains 1,422 pre-onset or successful windows, including 402 positives. Active scoring extends support to 3,907 windows by carrying terminal outcomes forward. AP is on a 0–1 scale.

| W&B run | Selected / total epochs | Train pre AP | Validation pre AP | Final validation pre AP | Active pre AP | All observed AP | Selected balanced BCE train / val |
|---|---:|---:|---:|---:|---:|---:|---:|
| [aux](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/2g4o8kxt) | 8/16 | 0.839 | 0.684 | 0.650 | 0.572 | 0.985 | 0.123 / 0.212 |
| [pooled](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/xxtbn0e2) | 36/40 | 0.789 | 0.678 | 0.665 | 0.572 | 0.984 | 0.147 / 0.231 |
| [raw](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/xyr52xxc) | 29/37 | 0.995 | 0.679 | 0.668 | 0.592 | 0.982 | 0.020 / 0.494 |

The [paired scene analysis](https://github.com/sunildkumar/cv_final_project/pull/63) found exploratory 95% intervals of −.025 to +.022 for raw minus pooled and −.034 to +.037 for auxiliary minus raw. Neither difference is resolved. The auxiliary predictor reduced validation token MSE by 34.5% relative to copying current tokens at its selected epoch. That gain did not establish an early warning benefit. Raw attention nearly memorized training. At the last auxiliary epoch validation balanced BCE rose to .412 from .212 while training BCE fell to .069. Including post-onset windows makes every model appear much stronger.

BS2 RTX 4090 runs shared initialization, order and CUDA RNG traces. The pooled run used BS1 RTX 3090. The train/validation means archive SHA256 is 727be4ddb38711084b377b504573c47eb0ed6d487e09c71827fd6ed0c141b82f. Artifacts live under ~/cv-task3-token-training/outputs/production on Bumbershoot. Labels remain provisional. Held-out scoring is deferred to the [follow-up campaign](https://github.com/sunildkumar/cv_final_project/pull/64) after joint selection.

## Reproduction

Use the locked training environment from the repository root, an allocated
GPU via CUDA_VISIBLE_DEVICES for fits, and the team's W&B credentials.
The shared Bumbershoot checkout is `~/cv-task3-token-training`. Choose fresh
output directories when repeating. [Token extraction](https://github.com/sunildkumar/cv_final_project/pull/61)
provides the raw manifest. The frozen labels are unchanged from the moderate
forecast sweep. The qualification manifest SHA-256 is
b2ed33b640da42ede5688ee373794a07bcadcf7fa47a310c1d3478e6066ad557.

```bash
set -euo pipefail
uv sync --project training --locked --extra cu128
export OMP_NUM_THREADS=2
run() { uv run --project training --locked --no-sync --env-file "$HOME/cv_final_project/.env" python -m "$@"; }
cache=~/cv-task3-tokens/outputs/production
labels=~/cv-task3-moderate/outputs/annotations/labels.jsonl
tiny=(--manifest "$cache/qualification.jsonl" --labels "$labels" --device gpu --wandb online --tiny --workers 0)
for arm in raw aux pooled; do
  run cv_final_project.raw_train fit --arm "$arm" "${tiny[@]}" --epochs 30 --output "outputs/tiny/$arm"
done
for arm in raw aux; do
  run cv_final_project.raw_train fit --arm "$arm" "${tiny[@]}" --epochs 4 --batch-size 32 --output "outputs/throughput32/$arm"
done
```

Use a196afe for production. The staging scan verifies each included train
and validation array against its manifest digest. Run it on BS2 to warm
the shared page cache for paired token fits. On BS1 also stage exact
float32 means for the pooled fit. Run each fit on its own allocated device.

```bash
inputs=(--manifest "$cache/manifest.jsonl" --labels "$labels")
run cv_final_project.raw_stage "${inputs[@]}"
run cv_final_project.raw_stage "${inputs[@]}" --output outputs/pooled-train-val.npz
for arm in raw aux pooled; do
  extra=()
  if [[ $arm == pooled ]]; then extra=(--pooled-cache outputs/pooled-train-val.npz); fi
  run cv_final_project.raw_train fit "${inputs[@]}" --arm "$arm" --device gpu --wandb online \
      --output "outputs/production/$arm" "${extra[@]}"
done
```

Each directory stores the configuration, probe observations, initial probe,
epoch history, best and final weights, prediction rows and selection hashes.
The [independent diagnostic analysis](https://github.com/sunildkumar/cv_final_project/pull/63)
checks masks, metrics and paired effects. The raw classifier is permutation
invariant over input tokens, relying on information already present in
V-JEPA features. Comparing pooled and raw also changes the head architecture.
