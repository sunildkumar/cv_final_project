# Joint supervised fine-tuning of a bottle placement forecast

## Question and fixed development protocol

Does joint supervised fine-tuning improve stable-placement discrimination
over the same frozen Transformer forecast and classifier? The primary
cutoff is 0.8 s before release. Report paired differences in balanced
accuracy and average precision relative to the frozen combined probe
(#74) and the direct supervised Transformer (#75). The other four leads
are descriptive. All comparisons use the same attempts and scene-bootstrap
draws. The prior experiments scored these assessment scenes during method
development, so this is exploratory reuse with one training seed.

- Reuse the LIBERO Goal 2 collection, including the original 140/30/30
  scene split, and the exact 0.2, 0.4, 0.8, 1.6 and 2.0 s pre-release
  clips from [the frozen cache](bottle-dynamics-cache.md). Use 321
  training and 81 validation attempts for each lead. The separately
  held assessment cache contains 60 eligible attempts. Development
  and assessment plans have SHA-256
  `977583d61305ce9334932d73b6d1419766e3790539f8ae2dfe9cc4ade3717c13`
  and `c9747397ec7c39c328d1061eb4eb82e9836491eca3ce11956d866210854713c1`.
  The input consists of frozen Agentview V-JEPA 2 tokens and the two
  existing current pooled vectors. The release-aligned setup assumes
  an observed release and a retrospective cutoff.
- Initialize the attention predictor from #74's selected 2.0 s feature
  forecast (Transformer, regression epoch 14, rate 0.0003). Initialize
  each lead's classifier from that lead's selected current-plus-forecast
  probe. Copy the train-only means, scales, weights and bias in their
  original FP64 representation and freeze the scaler buffers. The
  source probe selection has SHA-256
  `83100e41efd1e6957c10e4d08ced9cf36c9b2b311f83dca24f5c9c57a34eb41c`.
  Recompute the original scores from the archived forecast arrays
  and save both canonical and model-replayed logits. Verify frozen
  predictor outputs exactly in the original #74 episode-major batches
  of 32 across all leads. Require max absolute logit error at most
  1e-12 on these matched batches. Save the alternate per-lead batch
  replay as a numeric diagnostic. Epoch zero uses the exact frozen
  probe scores and threshold.
- Fit each lead independently. Unfreeze all predictor weights and
  jointly optimize the predictor and classifier with the binary endpoint
  only. Weight the two classes to have equal total train weight.
  Use AdamW, default betas and epsilon, weight decay 0.01, global gradient
  clipping at 1.0, batch size 32 including the tail, and seed 2026.
  Try predictor rates `1e-5` and `3e-5`, both with head rate `3e-4`.
  Shuffle per epoch with seed 2026 plus the epoch. CUDA uses BF16
  autocast in the predictor with FP32 weights and residual arithmetic.
  The classifier and classifier input normalization run in FP64.
  V-JEPA stays frozen and no future regression loss is used during
  supervised fine-tuning.
- Evaluate unweighted validation BCE before optimization and after
  each full epoch. Each candidate stops after five epochs without a
  strict BCE improvement or at epoch 20. Select minimum validation BCE,
  then earlier epoch, then lower predictor rate. Set a threshold by
  maximizing validation balanced accuracy, then closest to zero, then
  largest threshold. An epoch-zero winner keeps the sealed original
  threshold. Log online train weighted and unweighted BCE, validation BCE,
  and the head and input-projection gradient and parameter-change
  diagnostics. The all-zero original 2.0 s head gives the predictor
  zero classification gradients on the first update. Check for nonzero
  gradients over the subsequent updates.
- Fix and independently audit all selections before the assessment
  cache or score arrays are opened for this experiment. Verify the
  current clip identities, attempt IDs, labels, and scenes. Use the
  [direct run's](bottle-direct.md) already-paired assessment archive,
  SHA-256 `a085ed2a3313434e859b626e2d9d8d2d532bd314b8b9dafa34833b50d1ee395d`.
  Reuse 2,000 scene draws (PCG64 seed 2026, sorted scene IDs,
  group attempts by scene, skip single-class draws), and replay the
  frozen and direct bootstrap distributions exactly. An epoch-zero
  winner replays the original episode-major batching within the
  prespecified tolerance and uses the exact archived frozen scores. Report pointwise 95% percentile intervals.

The staged recipe differs from the direct control in previous data
exposure, objective, and checkpoint initialization. The comparison
measures this full recipe. The study has no matched-from-scratch
initialization ablation at the staged learning rates.

## Execution and reproduction

The initial source `9c203a29e853fa6dd9e4fcd02acedbeeb48526fd` tested
parity with per-lead minibatches. Both fit jobs exited before logging or
optimization. The maximum absolute validation or train logit deviations
reported by the parity checks were 0.002681 and 0.002482, above 0.002.
The retry matched the original batch layout. No optimization,
checkpoint selection or assessment protocol changed.

The successful jobs use dedicated HTTPS clone
`/millcreek/home/sunil/cv-bottle-finetune` on `bumbershoot2`
with fit and scoring source
`8bd6657088d77f5c91bdb6f03071d5b4843c94d1`.
The existing two-lock launcher verifies the authorized physical RTX 4090
UUID and live occupancy. The runtime uses PyTorch 2.11.0+cu128,
NumPy 2.5.5 and W&B 0.31.2, with training lock SHA-256
`e551df019d89cb3c744a7c8fd061d56020af8f01283a7b6a5fe4c251652b3664`.
The two GPU processes run in separate tmux sessions and each writes to
its own lead directories. All raw artifacts are under
`/millcreek/home/sunil/cv-bottle-finetune/outputs/development-8bd6657.OqlDhL`.

```bash
cd ~/cv-bottle-finetune
head=8bd6657088d77f5c91bdb6f03071d5b4843c94d1
git checkout --detach "$head"
cache=/millcreek/home/sunil/cv-bottle-dynamics-cache/outputs/development-a4a47ef.xpIUgI
dev="$cache/development"
oracle=/millcreek/home/sunil/cv-bottle-oracle/outputs/production-f370d37.JWsvHZ
frozen=/millcreek/home/sunil/cv-bottle-dynamics-fit/outputs/production-003e81e.WDqWCz
direct=/millcreek/home/sunil/cv-bottle-direct-fit/outputs/production-a9790ce.AFcJsd
run=$(mktemp -d "$PWD/outputs/reproduction.XXXXXX")
sha256sum -c "$dev/cache-freeze.sha256"

# Run these two commands in separate tmux sessions.
scripts/bottle-dynamics-stage.sh 0 "$head" "$run/admit-fit-0" bottle_finetune fit \
  "$dev" "$dev/plan.json" "$oracle" "$run" --frozen "$frozen" --wandb online --leads 16 4 8
scripts/bottle-dynamics-stage.sh 1 "$head" "$run/admit-fit-1" bottle_finetune fit \
  "$dev" "$dev/plan.json" "$oracle" "$run" --frozen "$frozen" --wandb online --leads 32 40

# After both successful exits, seal for independent development review.
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-lightning-cu128" PYTHONPATH="$PWD/src" \
  "$uv" run --project training --locked --no-sync python -m cv_final_project.bottle_finetune seal "$run"
sha256sum "$run/selection.json"

# Set reviewed_digest to the independently reviewed aggregate SHA-256.
test="$cache/test"
sha256sum -c "$test/cache-freeze.sha256"
scripts/bottle-dynamics-stage.sh 0 "$head" "$run/admit-score" bottle_finetune score \
  "$test" "$test/plan.json" "$oracle" "$run/scored" --wandb online \
  --selection "$run" --reviewed-digest "$reviewed_digest" \
  --reference "$direct/scored/predictions-and-bootstrap.npz"

git show fe7b2ea:scripts/plot-bottle-direct.py > "$run/plot-bottle-finetune.py"
"$uv" run --no-project --python 3.12 --with matplotlib==3.10.7 python \
  "$run/plot-bottle-finetune.py" "$run" "$run/figures" --staged --results "$run/scored/results.json"
```

## Development results

The runs used 218 positive and 103 negative training attempts from 109
scenes and 57 positive and 24 negative validation attempts from 27 scenes.
Both physical GPUs reproduced all 2,010 original frozen predictor vectors
exactly in the original layout. Canonical frozen head logits matched exactly
at all five leads in both splits. The diagnostic with per-lead batching
reached a maximum absolute logit difference of 0.002681. All selected
checkpoints reproduced their corresponding same-device validation logits
exactly. The original FP64 scalers matched bit-for-bit in all five selections.

| Lead | Selected backbone LR | Selected / stopped epoch | Frozen → selected validation BCE | Selected train BCE | Validation BA | Validation AP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 s | 0.00001 | 0 / 5 | 0.617194 → 0.617194 | 0.372522 | 70.6% | 81.1% |
| 0.4 s | 0.00001 | 0 / 5 | 0.649865 → 0.649865 | 0.389030 | 64.1% | 77.8% |
| 0.8 s | 0.00003 | 3 / 8 | 0.627603 → 0.626499 | 0.400292 | 67.1% | 78.0% |
| 1.6 s | 0.00001 | 0 / 5 | 0.624507 → 0.624507 | 0.440771 | 69.1% | 83.5% |
| 2.0 s | 0.00001 | 2 / 7 | 0.693147 → 0.614896 | 0.580730 | 65.7% | 83.7% |

Both optimizer groups received nonzero classification-loss gradients for
all ten fits. Across the fits the largest epoch-mean projection gradient
norm ranged from 0.197 to 0.434, and the largest epoch-mean head gradient
norm ranged from 0.558 to 0.991. Norms are measured after global clipping.
An independent two-clip CPU check at 2.0 s measured exactly zero predictor
gradient and nonzero head gradient on the initial step. The predictor
received a nonzero gradient on the second step.

The validation criterion selected updated checkpoints at 0.8 s and
2.0 s. All 35 predictor tensors changed in each selected update, with
overall L2 changes of 0.298309 and 0.106468. The corresponding head
changes including bias were 0.066728 and 0.101144. At the other three
leads both sets of parameters exactly match the initial frozen solution.
The primary lead's small validation BCE reduction accompanied lower
validation BA (70.5% → 67.1%) and AP (87.1% → 78.0%).

| Lead | W&B 0.00001 | W&B 0.00003 |
| ---: | --- | --- |
| 0.2 s | [osc5enim](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/osc5enim) | [vbu60ohx](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/vbu60ohx) |
| 0.4 s | [9nni50ck](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/9nni50ck) | [quqidg7f](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/quqidg7f) |
| 0.8 s | [ci425m4q](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/ci425m4q) | [f9t1k2ce](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/f9t1k2ce) |
| 1.6 s | [u2jrqw3u](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/u2jrqw3u) | [o1i4cx4c](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/o1i4cx4c) |
| 2.0 s | [wry3up2s](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/wry3up2s) | [0hiampw1](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/0hiampw1) |

Independent review recomputed every stop, selection and threshold from
the saved logits and confirmed parity, movement, gradients and frozen
scalers. The aggregate selection SHA-256
`0160e4c4a59d2e8cab5abfbf3a8e15d5d563589f7eead8b2776d5ea4d10f15d9`
was reviewed and cleared before assessment scoring. The receipt is
`independent-audit/development.jsonl` within the run directory.

## Exploratory assessment results

At the primary 0.8 s lead, staged fine-tuning reached **66.5% balanced
accuracy and 81.5% average precision** on 60 LIBERO Goal 2 attempts from
24 scenes (38 stable and 22 unstable). All four primary paired intervals
include zero. Relative to the frozen forecast, the staged model increased
sensitivity from 81.6% to 92.1% and reduced specificity from 54.5% to
40.9% at their validation-selected thresholds. [W&B assessment run](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/s5yxv8l2)

At the secondary 2.0 s cutoff, staged fine-tuning improved both point
estimates over the frozen probe, which gives every attempt the same
score. Its paired intervals versus the direct supervised control include
zero. This secondary comparison uses single-seed exploratory assessment
on reused scenes and pointwise intervals. The three epoch-zero selections
replayed their frozen assessment logits exactly.

### Balanced accuracy

| Lead | Staged fine-tuning | Frozen forecast probe | Direct Transformer |
| ---: | ---: | ---: | ---: |
| 0.2 s | 62.3% [53.3, 71.4] | 62.3% [53.3, 71.4] | 58.0% [45.5, 73.1] |
| 0.4 s | 69.1% [57.9, 82.2] | 69.1% [57.9, 82.2] | 66.3% [53.3, 79.2] |
| 0.8 s | 66.5% [53.8, 78.8] | 68.1% [52.2, 81.7] | 67.7% [52.8, 81.6] |
| 1.6 s | 59.8% [44.2, 73.2] | 59.8% [44.2, 73.2] | 53.7% [41.1, 66.7] |
| 2.0 s | 62.8% [50.3, 74.5] | 50.0% [50.0, 50.0] | 56.0% [44.2, 67.2] |

### Average precision

| Lead | Staged fine-tuning | Frozen forecast probe | Direct Transformer |
| ---: | ---: | ---: | ---: |
| 0.2 s | 80.9% [67.5, 92.6] | 80.9% [67.5, 92.6] | 72.3% [55.4, 90.1] |
| 0.4 s | 82.5% [67.3, 94.4] | 82.5% [67.3, 94.4] | 77.6% [68.2, 93.9] |
| 0.8 s | 81.5% [73.8, 92.2] | 82.5% [71.3, 92.5] | 78.0% [63.7, 91.9] |
| 1.6 s | 78.0% [63.8, 91.5] | 78.0% [63.8, 91.5] | 76.2% [65.5, 89.2] |
| 2.0 s | 83.2% [67.9, 93.3] | 63.3% [48.6, 77.4] | 78.2% [63.3, 90.5] |

### Paired differences in percentage points

Each estimate subtracts the comparison from staged fine-tuning within
the same scene draw. Brackets show pointwise 95% intervals. All 2,000
draws contained both classes.

| Lead | BA vs frozen | BA vs direct | AP vs frozen | AP vs direct |
| ---: | ---: | ---: | ---: | ---: |
| 0.2 s | 0.0 [0.0, 0.0] | +4.3 [−8.0, +14.7] | 0.0 [0.0, 0.0] | +8.5 [−5.8, +22.0] |
| 0.4 s | 0.0 [0.0, 0.0] | +2.9 [−13.7, +20.5] | 0.0 [0.0, 0.0] | +4.8 [−12.7, +15.5] |
| 0.8 s | −1.6 [−8.6, +6.9] | −1.2 [−10.1, +9.1] | −1.0 [−6.6, +6.2] | +3.6 [−4.9, +13.2] |
| 1.6 s | 0.0 [0.0, 0.0] | +6.1 [−14.2, +26.9] | 0.0 [0.0, 0.0] | +1.8 [−13.8, +15.0] |
| 2.0 s | +12.8 [+0.3, +24.5] | +6.8 [−6.8, +20.1] | +19.8 [+9.3, +30.8] | +5.0 [−4.6, +13.3] |

### Audit and artifacts

Independent assessment review verified all 300 decoded current clips and
both score and threshold references. The reviewer recreated all 2,000
draws and recomputed the 15 absolute and 10 paired rows, matching the
archived bootstrap values within 5.55e-16.

| Path within run directory | SHA-256 |
| --- | --- |
| `scored/results.json` | `b867b42fe3d3012e64d36982471c888d4cd6bad671c3196041dd62d686cdc5c1` |
| `scored/predictions-and-bootstrap.npz` | `ad597f543855b7a8f544b120d885507648085d9e18671b7e2fbebb8f38aec262` |
| `independent-audit/development.jsonl` | `967bc78401b0e9cdb68db856a09c72633c9af24e8f6b0114a39f67f61886f54b` |
| `independent-audit/held-out.json` | `d7af18d8071215c5888d66319acfe6625b64483d3c1b038ac9506cedbe42ddfd` |
| `selected-displacements.json` | `afc89d55cb35613723df1e80ae82b5e6ef68af816bd9fee7bf308e66b2bd3db3` |

Both figures are in `figures/` as PNG and PDF. `staged-fit-curves` shows
unweighted train and validation BCE, with the selected epoch marked.
`staged-held-out-comparison` shows absolute metrics and paired differences,
with the 0.8 s analysis highlighted.

The four final figures, selected parameter movement audit, score archive
and two independent receipts are covered by `result-freeze.sha256`,
SHA-256 `74074cc1ef8a14898a6862330bf8eb5778a18c474644b2954aa161cf2a895095`.
Both figures were visually checked after verifying their copied hashes.

Successful lease times were 137 s and 105 s for development and 12 s for
assessment, totaling 254 lease-seconds (0.071 GPU-hours). The two initial
parity exits used another 16 lease-seconds (0.004 GPU-hours). The run used
existing project GPU allocations and made no paid model API calls.
