# Predicting frozen video features for LIBERO Goal 2

## Question and development protocol

Can a forecast of the pooled V-JEPA 2 embedding 2.0 s after the current
clip add stable-placement information to a linear probe? This follows the
actual-future oracle experiment and reuses its episode splits and endpoint.
The 0.8 s pre-release lead is primary. The primary statistic is the paired
difference in balanced accuracy between current plus predicted and current
only, reported for both predeclared forecasting architectures. Average
precision and all other leads are secondary. Predicted-only is diagnostic.
The two primary estimates have pointwise intervals. Any apparent improvement
needs independent replication because this test partition was previously scored
for the oracle and its results motivated this follow-up.

- **Data and targets.** Use the audited production collection manifest
  `1add7bc382e4d35a5913178346004ed52ecbd209f25245aaa194c4a94978e6db` and frozen
  oracle membership plan `409b9a47753531bc94b3946867924bb42f67eabc3d1e2db8468bae46c965ce7d`.
  The plan assigns 140/30/30 entire scenes to train, validation and test. Dense
  dynamics training uses every valid planned window in train, including
  attempts without an observed release. Dense validation uses the corresponding
  windows in validation. Current clips consist of 16 native frames ending at
  frame 15 and every 20 frames thereafter with a complete clip ending 40
  frames later. Evaluation uses the exact five current cutoffs and eligible
  episodes from the oracle, with no nearest-window interpolation. The
  dynamics optimizer uses only clip pairs and receives no outcome or release
  labels. The linear probes use the oracle's binary outcome labels.
- **Cache.** Encode Agentview video at 20 Hz with the frozen
  `facebook/vjepa2-vitl-fpc64-256` checkpoint at
  `b3c1679b7c34d3255ef3547f27c7b226aefab26f`, 16 contiguous frames, the same
  preprocessing, BF16 CUDA autocast and SDPA as the oracle. Cache native
  encoder token grids in float16 for current inputs and calculate current and
  target token means in float32 before storage. Test has only evaluation
  windows and remains sealed until dynamics checkpoints and probe selections
  are frozen and reviewed.
- **Models.** The pooled residual MLP maps the exact current mean through two
  512-wide GELU hidden layers. The token Transformer projects the full
  native current token sequence to width 256, uses 16 learned queries with
  eight-head cross-attention over all tokens, processes the resulting queries
  with two eight-head Transformer encoder blocks and mean-pools the queries.
  Both models map to the pooled future dimension and add the output to the
  current mean. The final projection is zero initialized, making epoch zero
  exact persistence. The Transformer can attend to all current tokens and
  performs self-attention on the 16 queries. It does not train a full-grid
  future predictor.
- **Dynamics budget.** One seed (2026). Each family runs two learning rates,
  0.0003 and 0.001, for 12 complete epochs per rate. Use AdamW with default
  betas and epsilon, weight decay 0.01, batch size 32 and global gradient
  norm clipping at 1.0. Shuffle train windows each epoch without dropping
  tails. MSE in raw pooled-feature coordinates is the only optimization
  objective. Use FP32 weights and residual arithmetic, BF16 autocast on CUDA
  (MLP and attention), and FP32 squared error and cosine. Evaluate on all
  dense validation rows at initialization and after every epoch. Choose each
  family's minimum validation MSE across candidates, breaking ties by earlier
  epoch and then smaller learning rate. If the initial winner's best epoch
  is at least 10 and its epoch-12 validation MSE is at least 0.5% below its
  epoch-8 MSE, continue its epoch-12 model and optimizer to epoch 36 and
  reselect from the original and extended checkpoints. No other adjustments
  or additional attempts are planned. Log training and validation MSE and
  cosine at every scored epoch, plus persistence on the same rows. There is
  no pixel loss or decoded future RGB.
- **Probes and controls.** Fit current plus predicted and predicted-only
  `[predicted, predicted]` for each family and each lead, keeping dynamics
  frozen. Reuse the oracle's matched logistic optimizer, train-only feature
  scaling, L2 grid, update budget, parameters and validation BCE and threshold
  rules. That is 60 new candidate fits. Compare with the existing sealed
  current-only, current plus actual future, and actual-future-only controls
  on the same episodes. Compare persistence feature regression on the same
  support. Recompute absolute metrics and paired intervals from logits with
  2,000 scene draws at PCG64 seed 2026, grouping all attempts per scene per
  draw and skipping draws without both classes. Keep AP tied-score treatment
  unchanged. Compute validation and test anchor MSE and cosine against the
  actual future mean at all five leads. The classifier is event-aligned and
  assumes the retrospective release cutoff for evaluation.

[Actual-future oracle protocol](libero-bottle-oracle.md)
