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
