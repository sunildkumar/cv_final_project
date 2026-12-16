# Bottle latest-frame and training-budget controls

## Protocol frozen before GPU work

PAPER-05a tests the sensitivity of a supervised outcome classifier to clip
history. Use the matched 2 s development cohort from the [Transformer replication](bottle-matched-transformers.md).
It has 33,043 training windows from 700 scenes and 1,429 validation windows
from 30 disjoint scenes. The cohort uses the previous split and outcome
labels. The held-out split remains sealed.

Extract the latest observed frame of each current clip, at the inclusive
endpoint, and repeat it 16 times. Apply the [original cache protocol](bottle-continuous-cache.md),
including the V-JEPA 2 checkpoint revision
`b3c1679b7c34d3255ef3547f27c7b226aefab26f`, the original processor, SDPA,
BF16 autocast, batches padded to four and FP16 stored-token rounding before
FP32 4×4 and global pooling. Retain only pooled features in matched-row order.
The raw plan, pooled index and label NPZ SHA-256 digests are pinned in
`bottle_paper_cache.py`. Split episodes across two workers by their index in
the list of episodes with any matched windows, alternating between workers.
For each board, qualify four endpoints of one training episode and four of
one validation episode. Require bitwise agreement between isolated endpoint
frames and contiguous-clip endpoints, replayed contiguous pooled inputs and
the released pooled cache, and two constructions of repeated frame pooled
inputs. Require finite outputs, visible perturbation relative to the
contiguous input, and peak allocation below 22 GiB before expansion.

Use the archived global MLP and matched direct spatial Transformer recipes.
Train each architecture afresh on both visual conditions for seeds 2026–2028.
Use the same training-only inverse-frequency weights, seeds, input order,
AdamW (0.0003, weight decay 0.01), batch size 256, dropout 0.1, 20 epochs and
earliest highest validation macro-F1. Compute normalization separately for
each representation and visual condition using only the training rows.
Use the exact CPU recipe for the global model and the exact CPU recipe for
the primary direct model to make archived replay verifiable. Record predictions
and report per-class scores. This cohort supplies matched windows and has no
prespecified full at-risk streaming replay population. The fixed-window
comparison supplies no lead-time estimate.

PAPER-05 tests a forecast objective against equally budgeted supervised
backbone fitting using the real clips and the identical deployed architecture.
Initialize identical direct spatial Transformer backbones within each seed.
In stage one, fit both backbones for 20 epochs, with matched shuffle and batch
size 256. The forecast arm uses MSE on the global embedding at t+40 frames,
standardized by the training current statistics. The direct arm uses weighted
cross-entropy on the horizon label with a temporary identical classifier head.
Take the epoch-20 state for stage one in both arms. Record development
validation MSE or macro-F1 during the corresponding fit. Discard the direct
head, freeze the backbones and train a fresh identical head on current and
transformed features for 20 epochs. Use identical initialization and shuffle
for the two heads, with dropout 0.1. Select the earliest highest validation
macro-F1 in stage two. Both stages use AdamW at 0.0003, weight decay 0.01,
and 129 updates per epoch over 33,043 windows. Train at seeds 2026–2028 and
record step counts, stage-specific trainable parameters, measured stage wall
time, and peak CUDA allocation. Temporary direct-head compute and future
target access differ by design. Compare with archived pipelines descriptively.
The paired 05 fits use CUDA FP32 with TF32 disabled on BS2. A bounded smoke
run takes one training and one validation batch through each stage with both
objectives, verifies the fixed behavior and checks measured capacity.

For each contrast, report macro-F1 across all windows and per seed. Use 2,000
paired bootstrap draws of 30 validation scenes with replacement, RNG seed
2026, with all windows of a scene kept together. Reuse the scene draws across
seeds and arms, average seed-wise deltas before the percentile interval,
and report sample SD across seeds. Results are conditional on selected
checkpoints and reused validation scenes. This experiment compares use of
temporal history under a synthetic repeated-frame intervention.

GPU scope is BS2 UUIDs recorded by the launch wrapper, with project and host
locks and an enforced cutoff before 06:55 America/New_York on December 16,
2026. Runs and outputs use unique directories. No paid work, data extraction
outside the matched development cohort, or held-out scores are in scope.
