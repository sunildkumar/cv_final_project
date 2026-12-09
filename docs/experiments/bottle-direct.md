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

Pending development runs and independent selection review.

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
