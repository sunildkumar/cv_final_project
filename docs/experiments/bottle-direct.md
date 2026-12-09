# Direct supervised Transformer for LIBERO Goal 2

## Protocol frozen before fitting

Does the advantage of the token Transformer plus current embedding in [the
future prediction experiment](bottle-dynamics.md) persist against a direct
outcome classifier using the same backbone and inputs? The primary cutoff is
0.8 s before release. The four primary estimates are direct minus current-only
balanced accuracy and average precision, and direct minus current plus
Transformer forecast for those same metrics. All intervals are pointwise and
all other leads are descriptive. The held-out partition was already used in
the oracle and dynamics experiments, which motivated this comparison.
Treat results as exploratory.

- **Data.** Reuse [the audited collection and exact anchor clips](bottle-dynamics-cache.md)
  and [oracle membership and stability endpoint](libero-bottle-oracle.md).
  Freeze development plan SHA-256
  `977583d61305ce9334932d73b6d1419766e3790539f8ae2dfe9cc4ade3717c13`,
  held-out plan SHA-256
  `c9747397ec7c39c328d1061eb4eb82e9836491eca3ce11956d866210854713c1`,
  and oracle membership plan SHA-256
  `409b9a47753531bc94b3946867924bb42f67eabc3d1e2db8468bae46c965ce7d`.
  Use the exact same 321/81/60 eligible episodes and the five leads
  0.2, 0.4, 0.8, 1.6 and 2.0 s, with separate models per lead. Each
  input is the cached 2,048 × 1,024 native V-JEPA 2 token grid from the
  16-frame current Agentview clip, plus its native pooled mean and the
  corresponding original oracle current vector for the concatenated slot.
  Membership and decoded clip checks reuse the audited oracle and dynamics
  receipts. The oracle payload contains both pooled arms for verification.
  Only its current arm and the current token cache enter the model.
- **Model.** Start the same dynamics Transformer architecture from scratch
  (width 256, 16 queries, eight heads, two Transformer encoder blocks).
  Its zero-initialized residual projection maps to the pooled feature
  dimension and is added to the native current mean. Concatenate the exact
  oracle current vector with this residual pooled branch and apply a single
  linear logit. For each slot, fix per-coordinate mean and population
  standard deviation (floored at 1e-6) from that slot's training current
  vector before any update. All weights, including backbone, projection and
  logit, train end to end. The frozen video encoder is shared.
- **Optimization and selection.** One seed (2026) for initialization and
  shuffling. Each lead runs AdamW at learning rates 0.0003 and 0.001
  with default betas/epsilon, weight decay 0.01, batch size 32, FP32
  weights, BF16 CUDA autocast, and global gradient norm clipped to 1.0.
  The training objective is binary cross-entropy with stable label 1 and
  weight `0.5 / training class prevalence` for that label's class, with
  prevalence estimated from training only. Shuffle every epoch and retain
  the final partial batch. Evaluate unweighted validation BCE before the
  first update and after each complete epoch. Stop each candidate after
  five epochs without a strict improvement or 20 epochs, whichever
  comes first. Select the smallest validation BCE, then earlier epoch,
  then smaller learning rate. Select the logit threshold by the same oracle
  rule (maximize validation BA, then closest to zero, then larger logit).
  Training BCE after epoch zero is an online average of pre-update batches.
  Persist curves, validation logits, checkpoints and the threshold,
  and require exact same-device selected validation logit replay.
- **Comparison.** Reuse fixed current-only and current-plus-Transformer
  logits and thresholds from PR #74, prediction archive SHA-256
  `ca0ae9b80d5d1e307ee7af3dc8fdb034d302ac4fe1864bb6fb28cc1edb267a34`.
  Verify exact episode IDs, labels and scene IDs. Reuse all 2,000 paired
  scene bootstrap draws (PCG64 seed 2026, sorted scene IDs, group attempts
  together, skip one-class draws) and independently recompute both
  reference bootstrap curves. Report BA, AP, sensitivity, specificity,
  and paired gains in percentage points across the same held-out attempts.
  Freeze all five direct checkpoints and thresholds for independent
  review before touching held-out tokens or reference scores.
- **Scope.** Both models share an event-aligned cutoff derived from release,
  so the results address episodes with observed release under that alignment.
  Dynamics regression sees dense windows from 700 training attempts,
  including missed grasps, and receives pooled future features as targets
  before fitting its frozen linear probe. The direct model sees just 321
  labeled training episodes at each lead and trains the entire classifier
  on their binary labels. Differences in training exposure, objective,
  tuned budget and how the backbone is fit prevent isolating the effect of
  future prediction alone. The analysis uses one training seed.

## Execution

The development stage uses the dedicated normal clone
`/millcreek/home/sunil/cv-bottle-direct-fit` on `bumbershoot2`. The
locked training environment is the same qualification runtime used in #74
(`training/uv.lock` SHA-256
`e551df019d89cb3c744a7c8fd061d56020af8f01283a7b6a5fe4c251652b3664`).
GPU 0 fits the 0.8, 0.2 and 0.4 s leads, and GPU 1 fits 1.6 and 2.0 s.
Each job requires the host and project locks and a fresh exclusive lease
check for the assigned RTX 4090 UUID. The fit launch receives only the
development cache path. Ten candidate fits are planned. No retries or
additional tuning are planned unless needed to recover from an execution failure.

The development job used source
`a9790ce9c71695421375a5fa132c7ce819410c98` and run directory
`/millcreek/home/sunil/cv-bottle-direct-fit/outputs/production-a9790ce.AFcJsd`.
Both GPU admissions recorded physical UUID, boot ID, process identity,
training lock digest and exact parameters. Development source was fixed
in a detached checkout for the entire fit and scoring procedure.

### Reproduction

On `bumbershoot2`, use a dedicated normal clone and a fresh output
directory. The immutable reference arrays and cache locations below were
also used in #74. Execute the two fit commands in separate tmux sessions.

```bash
cd ~/cv-bottle-direct-fit
head=a9790ce9c71695421375a5fa132c7ce819410c98
git checkout --detach "$head"
cache_root=/millcreek/home/sunil/cv-bottle-dynamics-cache/outputs/development-a4a47ef.xpIUgI
dev="$cache_root/development"
oracle=/millcreek/home/sunil/cv-bottle-oracle/outputs/production-f370d37.JWsvHZ
original=/millcreek/home/sunil/cv-bottle-dynamics-fit/outputs/production-003e81e.WDqWCz
run=$(mktemp -d "$PWD/outputs/reproduction.XXXXXX")
sha256sum -c "$dev/cache-freeze.sha256"
scripts/bottle-dynamics-stage.sh 0 "$head" "$run/admit-fit-0" bottle_direct fit \
  "$dev" "$dev/plan.json" "$oracle" "$run" --wandb online --leads 16 4 8
scripts/bottle-dynamics-stage.sh 1 "$head" "$run/admit-fit-1" bottle_direct fit \
  "$dev" "$dev/plan.json" "$oracle" "$run" --wandb online --leads 32 40
```

After both processes exit successfully, seal all five selections. Request
independent review of the full aggregate digest, all referenced checkpoints,
validation predictions and training curves before accessing the test cache.
The launcher uses a fresh device admission for the scoring step.

```bash
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
runtime="$HOME/.local/share/cv_final_project/s5-lightning-cu128"
UV_PROJECT_ENVIRONMENT="$runtime" PYTHONPATH="$PWD/src" \
  "$uv" run --project training --locked --no-sync python -m cv_final_project.bottle_direct \
  seal "$run"
sha256sum "$run/selection.json"

# Set reviewed_digest to the independently reviewed aggregate selection digest.
test_cache="$cache_root/test"
sha256sum -c "$test_cache/cache-freeze.sha256"
scripts/bottle-dynamics-stage.sh 0 "$head" "$run/admit-score" bottle_direct score \
  "$test_cache" "$test_cache/plan.json" "$oracle" "$run/scored" --wandb online \
  --selection "$run" --reviewed-digest "$reviewed_digest" \
  --reference "$original/scored/predictions-and-bootstrap.npz"
```

Use the [plotting script](../../scripts/plot-bottle-direct.py) from PR #75
with Matplotlib 3.10.7. Save it as `"$run/plot-bottle-direct.py"` and run
`"$uv" run --no-project --python 3.12 --with matplotlib==3.10.7 python
"$run/plot-bottle-direct.py" "$run" "$run/figures" --results "$run/scored/results.json"`.

## Development results

Training used 218 stable and 103 unstable attempts from 109 scenes.
Validation used 57 stable and 24 unstable attempts from 27 scenes.
Each model had 2,374,913 trainable parameters, including the full
2,372,864-parameter Transformer backbone and a 2,049-parameter linear
head. The FP32 scale buffers are fixed. Runtime uses PyTorch 2.11.0+cu128,
NumPy 2.5.5 and W&B 0.31.2. No model API calls were made.

All five leads selected learning rate 0.0003 and replayed the saved validation
logits exactly. Validation curves were noisier at 0.001, and that rate had
higher minimum validation BCE at every lead. At 0.8 s, the first-epoch
train and validation BCE rose to 6.897 and 3.355 at 0.001, versus 1.770
and 1.854 at 0.0003. Both rates then recovered. Both produced finite logits
and nonzero data-loss gradients in the input projection at all five leads.
At 0.8 s the selected projection moved 0.8767 in L2 norm from initialization
and the validation logits had standard deviation 1.0344. The candidate's
largest logged epoch-average clipped projection gradient norm was 0.1316.

| Lead | Epoch selected / stopped | Train BCE at selection | Validation BCE at selection / stop | Validation BA | Validation AP | W&B learning rates 0.0003 / 0.001 |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0.2 s | 4 / 9 | 0.59751 | 0.56532 / 0.56650 | 66.2% | 78.2% | [0.0003](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/h23h5jd7), [0.001](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/79i9zea8) |
| 0.4 s | 5 / 10 | 0.70859 | 0.57238 / 0.68174 | 65.0% | 80.1% | [0.0003](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/jcuuw2ow), [0.001](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/jo7eavab) |
| 0.8 s | 4 / 9 | 0.59826 | 0.56761 / 0.59431 | 70.9% | 81.7% | [0.0003](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/7biiwum2), [0.001](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/8ugpt2u1) |
| 1.6 s | 1 / 6 | 1.06608 | 0.63094 / 0.94145 | 58.3% | 76.8% | [0.0003](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/50vt5pgh), [0.001](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/e2okpik8) |
| 2.0 s | 4 / 9 | 0.59962 | 0.59242 / 0.77893 | 64.5% | 79.2% | [0.0003](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/rd54ckos), [0.001](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/5cxav0b2) |

The two fit processes exited successfully. The aggregate seal
`66d09b1c6aaef04f2f2e8162a20cd25d4981634a060e419a62b5cf733532202e`
binds five checkpoints, all ten histories, all per-epoch validation logits
and the five sets of selected validation predictions and thresholds.

Independent review verified the seal, all 8,343 saved validation logits,
ten stopping decisions, five thresholds, train-only scale values and
2,010 current clip fingerprints. An independent CPU FP32 replay of 30
validation logits differed from the saved CUDA BF16 logits by at most
0.008507. The training process also required exact same-device replay
before writing each selection.

## Held-out results

At 0.8 s, the direct model reached **67.7% balanced accuracy and 78.0%
average precision** on 60 attempts from 24 scenes. Current only reached
59.2% BA and 77.2% AP, and current plus the Transformer forecast reached
68.1% BA and 82.5% AP. The direct model achieved nearly the same balanced
accuracy point estimate as the forecast arm. The forecast arm had the
higher average precision point estimate. All four primary paired intervals
included zero and allow improvements in either direction. These results
leave a benefit from forecasting over direct token supervision unresolved.

The test set had 38 stable and 22 unstable attempts. All 2,000 shared
scene draws contained both classes. Values in brackets are pointwise
95% scene-bootstrap intervals. The 2.0 s estimate of direct AP gain
was +14.8 points against both constant reference scorers. This secondary
result uses the same reused assessment scenes and has an unadjusted
interval. [Held-out W&B run](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/9gbs1zba)

### Balanced accuracy

| Lead | Direct Transformer | Current only | Current + Transformer forecast |
| ---: | ---: | ---: | ---: |
| 0.2 s | 58.0% [45.5, 73.1] | 64.2% [52.1, 76.9] | 62.3% [53.3, 71.4] |
| 0.4 s | 66.3% [53.3, 79.2] | 63.4% [48.7, 76.5] | 69.1% [57.9, 82.2] |
| 0.8 s | 67.7% [52.8, 81.6] | 59.2% [45.4, 72.1] | 68.1% [52.2, 81.7] |
| 1.6 s | 53.7% [41.1, 66.7] | 55.5% [44.1, 67.9] | 59.8% [44.2, 73.2] |
| 2.0 s | 56.0% [44.2, 67.2] | 50.0% [50.0, 50.0] | 50.0% [50.0, 50.0] |

### Average precision

| Lead | Direct Transformer | Current only | Current + Transformer forecast |
| ---: | ---: | ---: | ---: |
| 0.2 s | 72.3% [55.4, 90.1] | 76.9% [65.6, 90.7] | 80.9% [67.5, 92.6] |
| 0.4 s | 77.6% [68.2, 93.8] | 82.1% [69.3, 93.0] | 82.5% [67.3, 94.4] |
| 0.8 s | 78.0% [63.7, 91.9] | 77.2% [67.9, 90.6] | 82.5% [71.3, 92.5] |
| 1.6 s | 76.2% [65.5, 89.2] | 74.8% [64.3, 89.0] | 78.0% [63.8, 91.5] |
| 2.0 s | 78.2% [63.3, 90.5] | 63.3% [48.6, 77.4] | 63.3% [48.6, 77.4] |

### Paired gains

Values are in percentage points. Each difference subtracts the reference
score from the direct score on the same scene draw.

| Lead | BA vs current | BA vs forecast arm | AP vs current | AP vs forecast arm |
| ---: | ---: | ---: | ---: | ---: |
| 0.2 s | −6.2 [−16.3, +4.3] | −4.3 [−14.7, +8.0] | −4.5 [−19.0, +8.0] | −8.5 [−22.0, +5.8] |
| 0.4 s | +2.9 [−9.6, +17.0] | −2.9 [−20.5, +13.7] | −4.5 [−12.6, +10.0] | −4.8 [−15.5, +12.7] |
| 0.8 s | +8.5 [−3.0, +19.0] | −0.4 [−8.9, +10.3] | +0.8 [−8.4, +6.9] | −4.5 [−14.7, +5.1] |
| 1.6 s | −1.8 [−19.7, +15.8] | −6.1 [−26.9, +14.2] | +1.4 [−9.3, +12.9] | −1.8 [−15.0, +13.8] |
| 2.0 s | +6.0 [−5.8, +17.2] | +6.0 [−5.8, +17.2] | +14.8 [+3.1, +28.1] | +14.8 [+3.1, +28.1] |

### Class metrics at validation-selected thresholds

Sensitivity is recall for stable attempts. Specificity is recall for
unstable attempts.

| Lead | Direct sensitivity / specificity | Current sensitivity / specificity | Forecast arm sensitivity / specificity |
| ---: | ---: | ---: | ---: |
| 0.2 s | 84.2% / 31.8% | 92.1% / 36.4% | 97.4% / 27.3% |
| 0.4 s | 55.3% / 77.3% | 63.2% / 63.6% | 97.4% / 40.9% |
| 0.8 s | 76.3% / 59.1% | 68.4% / 50.0% | 81.6% / 54.5% |
| 1.6 s | 21.1% / 86.4% | 47.4% / 63.6% | 60.5% / 59.1% |
| 2.0 s | 71.1% / 40.9% | 100.0% / 0.0% | 100.0% / 0.0% |

### Audits, figures and elapsed time

The scoring job verified the selected artifact hashes and held-out cache
provenance, and exactly replayed both reference bootstrap curves. The
independent held-out audit verified all 300 decoded current clip
fingerprints, both reference score arrays, all draw memberships, 15
absolute rows and 10 paired rows. Its independent bootstrap implementation
matched within 5.56e-16. CPU FP32 replay of 30 held-out logits differed by
at most 0.006123 from CUDA BF16. [Prior reference audits](bottle-dynamics.md#audit-and-artifacts)

The server run directory retains the following artifacts.

| Artifact | SHA-256 |
| --- | --- |
| `scored/results.json` | `d0e5169c28fb9c6d08716f514624894d59b9b07717d7efe90ab7578568746413` |
| `scored/predictions-and-bootstrap.npz` | `a085ed2a3313434e859b626e2d9d8d2d532bd314b8b9dafa34833b50d1ee395d` |
| `independent-direct-review/development.json` | `155c24333a8b48ee87c68fa435a72d06b4c68ee3f48c08d69ed366cde9b2a2f6` |
| `independent-direct-review/heldout.json` | `2face3222d71f249101b81e86fbd2ffda85e16fa2b2e72b5b58aca84395c59a4` |
| `result-freeze.sha256` | `1e66d575e10bb4672c5f53cc7f023aea3712f62712af2f9f5a8f4e06dfe0010a` |

Use `figures/direct-fit-curves.{png,pdf}` for unweighted train and
validation curves, and `figures/direct-held-out-comparison.{png,pdf}`
for absolute metrics and paired gains across leads. Shaded bands and
vertical bars show pointwise 95% intervals. The gray vertical band marks
0.8 s. Both PNGs were visually checked. The learning-curve PNG reproduced
byte-for-byte when generated again alongside the test figure.

The GPU 0 and GPU 1 fit jobs held their leases for 220 and 138 seconds,
respectively. The held-out scorer held GPU 0 for 14 seconds, for a total
of 372 lease-seconds (0.103 GPU-hours). This includes loading, W&B logging,
selection validation and scoring overhead. There were no failed GPU
stages or retries. No additional seeds, new scenes or online release
detector were evaluated.
