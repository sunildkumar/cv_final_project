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
