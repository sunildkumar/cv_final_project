# Conditional VAE bottle forecasts at 140 and 700 training scenes

## Protocol fixed before production fitting

Does nested expansion from 140 to 700 initial scenes improve probabilistic
frozen-feature forecasts or bottle placement decisions? The [scaling study](bottle-scaling.md) and [deterministic protocol](bottle-scale-baselines.md)
define the common data and controls. Here the target is the native frozen
V-JEPA 2 pooled feature 40 frames after each dense current window. The
input is the same 16-frame current clip’s cached token sequence. The
validation register is the same original 30 scenes at both scales. Each
original and added scene has five attempt slots. The old 30 assessment
scenes are retired. A separate, shared register of 150 new scenes stays
sealed through selection. Sample counts, including realized eligible
attempts and dense pairs, are recorded from both hashed development
indices. The reviewed 140-scene development index is
`8ccf47a18abf7a4d19eb3a834987a933e85a9f26c5cbabefd5f3602580150cdb`.
The 700-scene release hash is supplied at admission. The primary
release-aligned cutoff is 16 frames or 0.8 seconds before release. The
4, 8, 32 and 40 frame cutoffs are descriptive.

- Reuse the deterministic #74 16-query token Transformer encoder,
  width 256, two encoder blocks and eight attention heads. Predict
  diagonal Gaussian mean and log standard deviation for 16 latent
  coordinates from encoded context. The training posterior additionally
  sees a 64-wide projection of the future-minus-current pooled residual.
  Log standard deviations are clamped to [-5, 3]. Decode from context
  and one latent sample with a nonlinear GELU branch and a shared
  zero-initialized linear output. Add that residual to the native
  current pool. The deterministic model's parameter count is 2,372,864
  at feature width 1024. The CVAE has 2,526,848 trainable parameters
  at the same width, 6.49% more.
- Train with one reparameterized posterior sample per dense pair,
  reconstructing the future with per-coordinate MSE divided by 0.025887
  (the archived 1x training persistence MSE). Use that same fixed scale
  at both data sizes. Add `beta * KL(q || p)`, summing latent KL in nats.
  The two target weights are .001 and .01. Linearly warm up from zero
  to the target weight by epoch 12. Each starts from identical seed-2026
  initialization and sees the same seeded batch order and posterior
  standard normal noise stream at each scale.
- Batch 32, AdamW (LR 0.0003, betas .9/.999, epsilon 1e-8, decay .01)
  and global gradient norm clipped at 1. CUDA runs with BF16 autocast
  and float32 Gaussian algebra and scores. A candidate trains for
  12–48 epochs. Once the minimum completes, stop after eight epochs
  without an energy reduction of at least 0.1% of the magnitude of
  the patience reference. Select across all observed epochs by
  smallest exact validation energy, earlier epoch, then smaller target
  KL weight. Epoch zero is eligible and replays persistence.
- At every validation pass, draw 100 independent samples per dense
  window only from the conditional prior. Reset the CPU standard-normal
  generator to seed 20261209 at the start of each complete pass with
  canonical order and batch size 32. Validation and assessment use
  separate roles. Within each role all candidates receive the same
  standard-normal draws in canonical order. Prior forecasts never
  call the posterior. The primary selection score per example is the average
  draw-to-target distance minus half the average distance across
  distinct pairs of draws. Euclidean distance is in feature units
  normalized by the square root of feature width. Report the pairwise
  term, prior-mean MSE and cosine, sample variance, prior scale, latent
  center ablation MSE and shift from sample mean, and train loss,
  posterior reconstruction, KL and gradients. Ratios of predictive
  spread to realized prior-mean error assess calibration. Pairwise spread
  at fixed input and the latent-center ablation quantify sensitivity.
  Treat small KL, negligible output spread, or low coverage as diagnostic
  results. The model must update and replay its selected validation
  metrics to qualify as a fit. Large output variation alone does not
  establish calibration.
- Save selected weights, all epoch histories, train/validation ordered
  pair membership, runtime, W&B URLs and the selection file SHA-256.
  Record run names, optimizer updates and wall time. No checkpoint
  selection is based on endpoint outcomes or fresh assessment. After
  choosing the checkpoint, record validation anchor CRPS, coverage,
  and interval widths along the fixed original oracle direction. Seal
  this diagnostic with the fit artifacts.
- At the 700-scene scale, also evaluate a matched post-epoch objective
  and distribution diagnostic. Use all validation dense pairs and the
  same count of training pairs, sampled uniformly without replacement
  from the canonical training windows by PCG64 seed 20261210 and held
  fixed across epochs and candidates. At the post-epoch weights, run
  each split with evaluation mode and no gradients, logging one
  posterior reconstruction per window, KL, the current weighted
  objective, prior-mean MSE and 100-draw prior energy. Use a separate
  fixed standard-normal stream (seed 20261210) for the posterior
  objective. The prior uses its existing 20261209 stream. Posterior
  targets enter only the diagnostic objective after prior prediction.
  The diagnostics do not update weights, change the optimization RNG,
  or enter selection, which still uses the original validation prior
  energy. Seal the sampled training membership and publish matched
  curves separately from online optimization losses.
- After release, compare the deterministic Transformer forecast, the
  CVAE sample mean feature, and the mean of 100 CVAE sample-specific
  probabilities with the same frozen combined readout. For the mean
  feature arm, linearity makes the average of per-draw logits equal to
  the logit at the mean feature. For the mean probability arm, take the
  logit of the mean probability with a stable log-sum-exp calculation.
  Use the fixed original oracle threshold for both scales and give
  separate scale-specific readout rows with their fixed thresholds.
  Report balanced accuracy, average precision, Brier score and binary
  log loss. No thresholds are recalibrated for the CVAE.
- Use the same original deterministic assessment membership, thresholds,
  point forecasts and PCG64 scene draw matrix, verifying their hashes and
  reconstructing baseline oracle logits from the point features. Summarize
  paired 95% scene bootstrap intervals for balanced accuracy and average
  precision. Report assessment RMS-normalized energy and oracle-direction
  CRPS, mean error, variance, central 50/80/90% empirical coverage and
  interval widths, and class separation with paired scene intervals.
  Projection units are the future contribution to the readout logit,
  with a common centering convention within each readout. Use the
  same prediction order for every method. Draws are nested within an
  attempt. Intervals describe group sampling conditional on one seed
  and fixed selected models.

## Reproduction

From the pinned normal checkout
`/millcreek/home/sunil/cv-bottle-scale-cvae`, use the
existing lease launcher, the approved head and physical GPU, and the
locked cu128 runtime. The original fit used `bumbershoot2` GPU 0.
The 700-scene fit moved to `bumbershoot1` GPU 3 after the development
cache worker released the device. Its locked full-shape BF16 qualification
used 32 synthetic 2,048-token, 1,024-feature inputs, two optimizer updates,
and 100 prior draws per observation. It reproduced the exact zero-readout
persistence initialization and prior metrics matched with diagnostics
enabled and disabled. Peak allocated memory was 530,125,312 bytes.
The runtime and fixture receipts are under
`/millcreek/home/sunil/cv-bottle-scale-cvae/outputs/scale-v1-bs1-cuda-qual.jt2rm3`. The development index SHA-256 must be the reviewed
hash of that scale’s released index. Supply new directories for each
attempt. The 700-scene cache favors a host-local overlay because full
NFS reads dominate epoch time. Stage from the verified development
index using the byte-exact overlay helper with CUDA hidden. The helper
prioritizes validation episodes, copies all three feature arrays per
selected episode up to the byte budget, and verifies their hashes
against the released shard manifests. It preserves the canonical
dataset order and reads remaining episodes from the original NFS paths.
The worker verifies the overlay receipt and every staged array on
attachment. The 700-scene fit selection and W&B record the overlay
digest and episode count. The learning rate, shuffled order, fitting
budget and checkpoint rule remain as declared above.

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH="$PWD/src" "$uv" run --project training --locked --no-sync \
  python -m cv_final_project.bottle_scale_overlay \
  "$cache/development-index-700.json" "$sha700" "$local_overlay" --gib 50
export BOTTLE_SCALE_OVERLAY="$local_overlay/overlay.json"
export BOTTLE_SCALE_OVERLAY_SHA256="$reviewed_overlay_sha"
```

Attach the overlay only for its matching development index and host.

```bash
launch=(bash scripts/bottle-dynamics-stage.sh "$gpu" "$head")
"${launch[@]}" "$run/admission-140" bottle_scale_cvae \
  "$cache/development-index-140.json" "$sha140" "$run/140" --oracle "$oracle"
"${launch[@]}" "$run/admission-700" bottle_scale_cvae \
  "$cache/development-index-700.json" "$sha700" "$run/700" --oracle "$oracle"
```

After the combined deterministic and CVAE release, use the verified
deterministic assessment outputs as the point forecast and bootstrap
controls. The CLI verifies release, checkpoints, indices and baseline raw
artifact hashes.

```bash
"${launch[@]}" "$run/admission-assessment" bottle_scale_cvae_score \
  --small-index "$cache/development-index-140.json" --small-index-sha "$sha140" \
  --large-index "$cache/development-index-700.json" --large-index-sha "$sha700" \
  --small-fit "$small_fit" --small-fit-sha "$small_fit_sha" \
  --large-fit "$large_fit" --large-fit-sha "$large_fit_sha" \
  --small-cvae "$run/140/selection.json" --small-cvae-sha "$small_cvae_sha" \
  --large-cvae "$run/700/selection.json" --large-cvae-sha "$large_cvae_sha" \
  --test-index "$test_index" --test-index-sha "$test_index_sha" \
  --release "$release" --release-sha "$release_sha" \
  --baseline "$baseline" --baseline-sha "$baseline_results_sha" \
  --baseline-predictions-sha "$baseline_predictions_sha" \
  --baseline-forecasts-sha "$baseline_forecasts_sha" --output "$run/assessment"
```

## Evidence

The 140-scene development fit is sealed. The 700-scene fit and held-out
assessment are pending.

### 140-scene development fit

The frozen source `0371d6ebca18992914017b20063a0c5da697463b` used the
original `scale-v1` development index above with 7,309 train and 1,485
validation dense pairs. The eligible release anchors included 321 train
and 81 validation attempts across 109 and 27 scenes, respectively. The
same locked cu128 runtime ran on bumbershoot2 RTX 4090 physical GPU 0
with seed 2026 and the declared prior evaluation seed. The run took
2,204 s (36.7 min) with CUDA BF16 and no GPU retry.

| Target KL weight | Validation-best epoch | Stop epoch | Fitting updates | Validation energy (normalized feature units) | W&B |
| ---: | ---: | ---: | ---: | ---: | --- |
| **0.001** | **29** | 37 | 8,473 | **0.081334** | [Run g3b3vaum](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/g3b3vaum) |
| 0.01 | 21 | 29 | 6,641 | 0.083854 | [Run 6rht1qn0](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/6rht1qn0) |

The selected prior's dense validation energy was 0.081334 versus
0.156288 for persistence and 0.108739 for its point sample mean.
Its prior-mean MSE was 0.013242 versus 0.027538 for persistence.
Mean pairwise draw distance was 0.097189 normalized feature units,
and sample variance averaged 0.005888 per feature, 44.5% of the
sample-mean MSE. The corresponding training posterior MSE and KL were
0.004019 per feature and 10.7169 nats. The pairwise spread confirms
latent sensitivity for fixed inputs.

At the 0.8 s release cutoff, the fixed original oracle direction
had empirical coverage of 38.3%, 63.0% and 82.7% for the nominal
50%, 80% and 90% intervals across 81 validation attempts. The mean
interval widths were 2.208, 4.370 and 5.634 logit units, and CRPS was
1.466 logit units. Projection variance was 3.443 squared logit
units against prior-mean MSE of 8.572 squared logit units. This
validation distribution was underdispersed along the decision
direction. Outcome scores require the sealed matched assessment.

The selection file is
`bumbershoot2:/millcreek/home/sunil/cv-bottle-scale-cvae/outputs/scale-v1-140.K51k9i/fit/selection.json`
with raw SHA-256
`04c3a89a77ee2ba312a14ea92565eed21d2cf096777fb2bcd59ec7aaf89c2329`.
A separate CPU check reconstructed both stopping and selection rules
from the exact curves, verified the sealed checkpoint and metadata
hashes, and checked the selected validation replay and all five
projection leads. The launcher exited 0. Its `admission/released.txt`
receipt confirms release at 2026-12-10 00:21:57 UTC, no compute
process, 2 MiB in use and both GPU locks free. No held-out cache was
opened.


### Frozen original oracle on 140-scene validation

The 81 validation attempts (57 positive, 24 negative, 27 scenes) used
the same archived #73 combined oracle checkpoint at each cutoff and
its unchanged threshold. The actual and identity controls used
archived #73 pools. The Transformer used the hash-bound #74 CUDA BF16
development predictions, and the CVAE used 100 original-seed prior
draws per attempt in locked CPU float32. Every arm used the original
float64 concatenate, normalize and matrix-vector readout. This is a
descriptive validation diagnostic at a fixed threshold.

Each table entry gives balanced accuracy / average precision in percent.

| Time before release | Actual | Identity | Transformer | CVAE mean feature | CVAE mean probability |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 s | 87.61 / 97.46 | 51.32 / 77.77 | 67.21 / 76.48 | 63.38 / 77.89 | 63.38 / 80.61 |
| 0.4 s | 85.86 / 96.55 | 54.39 / 80.53 | 64.36 / 81.63 | 61.40 / 82.50 | 59.43 / 85.39 |
| **0.8 s** | **84.98 / 96.62** | **56.14 / 81.01** | **66.12 / 86.37** | **71.05 / 90.21** | **67.87 / 88.89** |
| 1.6 s | 81.36 / 93.19 | 70.07 / 89.70 | 72.70 / 85.17 | 74.89 / 87.15 | 74.56 / 86.69 |
| 2.0 s | 64.91 / 84.37 | 59.87 / 83.80 | 62.17 / 78.96 | 60.75 / 79.28 | 60.75 / 79.55 |

At 0.8 s, the original validation attempt
`goal2-scene-0086-attempt-0` is a positive exactly at the frozen
logit cut of 0.9520335252662104 and counts as a positive prediction.
The initial replay on independently encoded native #74 pools moved
the logit 3.12515e-7 below threshold and dropped balanced accuracy to
84.10% with AP unchanged. The maximum native-archive difference
across 402 anchors was 3.81470e-6 per pooled slot. Factoring the
readout by slot also moved the archived threshold-tied row downward
by 4.66e-15. Literal archived inputs and original readout arithmetic
reproduce all five original actual-future validation score records
exactly. The revised replay confirms that at 0.8 s the CVAE sample
mean had higher BA and AP than averaging the sample probabilities.

Use `scripts/score-bottle-cvae-validation.py` with the 140-scene index
and SHA above, the original deterministic seal and SHA from the
[baseline report](bottle-scale-baselines.md), the 140-scene CVAE
selection and SHA above, and the original oracle root. Run from the
pinned checkout with the same locked training runtime, CUDA hidden,
and pass the six reviewed path/hash arguments `--index`,
`--index-sha`, `--baseline`, `--baseline-sha`, `--selection`, and
`--selection-sha`. The script also takes `--oracle` and a fresh
`--output` directory. The exact replay's scores and predictions are
in `bumbershoot2:/millcreek/home/sunil/cv-bottle-scale-cvae/outputs/scale-v1-140.K51k9i/validation-frozen-oracle-archive/`.
The raw score JSON SHA-256 is
`af99e5a8e5d031aaa631654a24555d4db6ea38b7a1e26bc7abb2e5c5950ea968`.
The original native CPU replay is preserved in the sibling
`validation-frozen-oracle-cpu/`. The versioned script on the locked
server at source `d1a342904ce3fb4d3cd9d93f3cc96cbc32ddbad7`
produced byte-identical predictions at SHA-256
`7c8f850f923f3d8cd79a076ceff4164d0bbcc2482b6c04e21ac1cbf945296277`.

### CPU qualification

At source `0371d6ebca18992914017b20063a0c5da697463b`, 13 targeted CPU
tests passed locally and on `bumbershoot2` under the locked PyTorch
2.11.0+cu128 runtime with CUDA hidden. The locked environment used
`training/uv.lock` SHA-256
`e551df019d89cb3c744a7c8fd061d56020af8f01283a7b6a5fe4c251652b3664`.
The encoder-enabled local suite passed 338 tests with five skips. Fixtures verify prior isolation,
exact initialization, Gaussian KL, energy and CRPS arithmetic, sealed
evidence and checkpoint replay, stable oracle averaging, aligned
prediction axes, and reuse of the deterministic scene draws. The two
plot layouts were rendered from the synthetic pipeline and visually
checked. The first remote invocation stopped before running Python
because the fresh clone lacked an `outputs/` directory. Creating that
ignored directory resolved the setup failure.

The separate two-mode synthetic exercise uses 128 training and 128
validation vectors (four features), with residuals exactly -1 or +1
along all coordinates. The lower and upper mode probabilities are
75% and 25% for one visible input condition and the reverse for the
other. It uses the same model and optimizer path with a toy-specific
training budget. The initial production-relative setting learned a
low posterior MSE of 0.00275, but the prior nearly missed both rare
modes. The subsequent settings increased the relative KL penalty
and training time together. Mode masses below are the fraction of
prior draws below -0.5 or above +0.5, with the remaining draws between
these thresholds. The point reference is the analytic conditional
mean, with energy 0.71875 on the same validation vectors.

| Toy epochs | KL weight | Reconstruction scale | Prior energy | Lower / upper mass, condition 0 | Lower / upper mass, condition 1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | 0.01 | 0.025887 | 0.6202 | 26.34% / 0.02% | 0.00% / 57.57% |
| 160 | 0.10 | 1.0 | 0.4233 | 66.22% / 2.41% | 2.04% / 73.34% |
| 240 | 0.25 | 1.0 | 0.4082 | 59.76% / 8.57% | 4.90% / 70.11% |
| 480 | 0.20 | 1.0 | 0.3507 | 66.47% / 20.66% | 19.04% / 67.70% |

These values were measured on macOS with CPU PyTorch 2.15.0. The
480-epoch run put mass in both mode regions for both conditions and
improved energy over the point reference. Rare modes remained
underweighted and about 13% of the draws fell between modes. The
qualification establishes latent-dependent, partially multimodal
recovery on this synthetic task. The production setting remains the
predeclared two-weight budget above. The locked bumbershoot2 CPU
replay of the final toy setting returned energy 0.3508. The lower
and upper masses were 66.45% and 20.64% for condition 0, and 19.06%
and 67.67% for condition 1. The test log, runtime identity and toy
JSON are in
`bumbershoot2:/millcreek/home/sunil/cv-bottle-scale-cvae/outputs/scale-v1-cpu.Kaptni/`.

```bash
OMP_NUM_THREADS=1 uv run --locked --extra encoder pytest -q \
  tests/test_bottle_scale_cvae.py tests/test_bottle_scale.py tests/test_bottle_dynamics.py
PYTHONPATH="$PWD/src" uv run --locked --extra encoder python scripts/qualify-bottle-cvae.py \
  --beta .2 --reconstruction-scale 1 --epochs 480
uv run --no-project --python 3.12 --with matplotlib==3.10.7 python \
  scripts/plot-bottle-scale-cvae.py "$run/140" "$run/700" "$run/figures" \
  --results "$run/assessment/results.json"
```


### Matched diagnostics qualification

Before the 700-scene fit, 15 targeted tests passed in the locked
server CPU runtime at source `d1a342904ce3fb4d3cd9d93f3cc96cbc32ddbad7`.
They include the 700-scene control-flow fixture, diagnostic RNG
isolation, unchanged prior selection values, sealed diagnostic
membership and archived 140 compatibility. The encoder-enabled
local suite passed 340 tests with five skips. The matched post-epoch
figure was rendered and checked using synthetic curves. The locked
test and archived replay artifacts are in
`bumbershoot2:/millcreek/home/sunil/cv-bottle-scale-cvae/outputs/scale-v1-matched-cpu.yMPw5L/`.
