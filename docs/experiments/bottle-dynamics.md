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
  performs self-attention on the 16 queries. The target is one pooled
  future vector.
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
  cosine at every scored epoch, plus persistence on the same rows. The
  optimization and diagnostics operate in feature space.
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

## Qualification and execution

The production development cache plan has SHA-256
`977583d61305ce9334932d73b6d1419766e3790539f8ae2dfe9cc4ade3717c13`.
It calls for 7,309 training and 1,485 validation dynamics pairs, plus five
exact evaluation anchors each for 321 training and 81 validation episodes.
An anchor can also occur among the dense pairs. Missed-grasp attempts
contribute 4,914 training pairs from 378 attempts and 897 validation pairs
from 69 attempts. These attempts have no observed release or measured
placement label. Dense regression metrics weight pairs equally, so longer
attempts contribute more windows. The production collection, scene split
and intervention outcome are described in the oracle report.

The training and scoring checkout on `bumbershoot2` is
`/millcreek/home/sunil/cv-bottle-dynamics-fit` at
`003e81e959851cb34973948de85feeeafe806c98`. The training lock SHA-256 is
`e551df019d89cb3c744a7c8fd061d56020af8f01283a7b6a5fe4c251652b3664`.
The runtime uses PyTorch 2.11.0+cu128, NumPy 2.5.5 and W&B 0.31.2.
The two admitted devices are NVIDIA RTX 4090s. The shell launcher acquires
both host and project locks, verifies the physical UUID and occupancy,
and records admission and exit metadata. Runs log metrics and settings
to the project W&B team.

A separate qualification exercised a synthetic batch of 32 pooled vectors
and full 2,048 × 1,024 current token grids. On GPU 1, epoch zero matched
persistence exactly for both families. Three optimizer updates produced
finite, nonzero gradients and reduced the fixture MSE. Checkpoint replay
reproduced all fixture metrics exactly. The peak allocated memory was
49.6 MB for the MLP and 532.8 MB for the Transformer. The three CPU tests
covered initialization, residual updates and matched probe feature
construction and clip order. The synthetic losses qualify mechanics and
capacity only. The qualification log and admission evidence are at
`outputs/qualification-003e81e.giLqaB/` in the server checkout.

### Reproduction

Use fresh output directories and run the production cache audit and
physical device admission before fitting. The input paths below identify
the original shared artifacts. The same commands can use a fresh run
directory and the actual released GPU slot.

```bash
cd ~/cv-bottle-dynamics-fit
head=003e81e959851cb34973948de85feeeafe806c98
cache_root=/millcreek/home/sunil/cv-bottle-dynamics-cache/outputs/development-a4a47ef.xpIUgI
dev="$cache_root/development"
oracle=/millcreek/home/sunil/cv-bottle-oracle/outputs/production-f370d37.JWsvHZ
run=$(mktemp -d "$PWD/outputs/reproduction.XXXXXX")
sha256sum -c "$dev/cache-freeze.sha256"

scripts/bottle-dynamics-stage.sh 0 "$head" "$run/admit-mlp" bottle_dynamics \
  "$dev" "$dev/plan.json" mlp "$run/mlp" --wandb online
scripts/bottle-dynamics-stage.sh 1 "$head" "$run/admit-transformer" bottle_dynamics \
  "$dev" "$dev/plan.json" transformer "$run/transformer" --wandb online
scripts/bottle-dynamics-stage.sh 0 "$head" "$run/admit-probes" bottle_dynamics_probe fit \
  "$dev" "$dev/plan.json" "$oracle" "$run/mlp" "$run/transformer" "$run/probes" --wandb online
sha256sum "$run/probes/selection.json"
```

The two dynamics jobs may run concurrently with separate leases. The
probe stage keeps both dynamics checkpoints frozen. Before any new test
feature access, the independent audit must approve the complete probe
selection and its recursively hashed checkpoint files.

```bash
# Set seal to the exact reviewed probe selection SHA-256.
test_cache="$cache_root/test"
scripts/bottle-dynamics-stage.sh 0 "$head" "$run/admit-test" bottle_dynamics_probe test \
  "$test_cache" "$test_cache/plan.json" "$oracle" "$run/mlp" "$run/transformer" \
  "$run/probes" "$seal" "$run/scored" --wandb online

git show 9051322:scripts/plot-bottle-dynamics.py > "$run/plot-bottle-dynamics.py"
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
"$uv" run --no-project --python 3.12 --with matplotlib==3.10.7 python \
  "$run/plot-bottle-dynamics.py" "$run/mlp" "$run/transformer" "$run/figures" \
  --results "$run/scored/results.json"
```

## Development measurements

The run directory is
`/millcreek/home/sunil/cv-bottle-dynamics-fit/outputs/production-003e81e.WDqWCz`
on `bumbershoot2`. Both fits started after the full development cache audit.
The audit rehashed all token payloads and matched all 4,020 decoded current
and target clips to the earlier oracle for its 402 development episodes.
Oracle re-encodes differed by at most `3.815e-6` per pooled coordinate.
The matched classification arm uses the original oracle vector in its
current slot and the new frozen predictor's output in its forecast slot.
[Cache audit](bottle-dynamics-cache.md)

The MLP's initial winner at learning rate 0.0003 improved validation MSE
from 0.014036 at epoch 8 to 0.013931 at epoch 12, satisfying the continuation
rule. Its selected epoch was 27 out of 36. The 0.001 candidate reached its
minimum validation MSE of 0.014729 at epoch 7 out of 12. At the selected low-rate
epoch, online training MSE was 0.010624, compared with 0.025887 at initialization.
The selected checkpoint replayed dense validation MSE 0.013646 and cosine
0.997557, versus 0.027538 and 0.995052 for persistence on the same 1,485 windows.
This is a 50.4% reduction in mean squared feature error. Independent CPU
FP32 replay gave MSE 0.013646. The MLP used 1,312,768 trainable parameters
and took 143.2 s from the start of its tracked fit through checkpoint replay,
including checkpoint validation. [MLP training curves](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/fgydvp11)

An early CPU FP32 check used the frozen MLP on all 81 eligible validation
episodes at the five exact pre-release anchors. It measured lower MSE than
persistence at every lead. At 0.8 s, MSE was 0.013507 versus 0.023298 and
cosine was 0.997580 versus 0.995826. Among 57 stable outcomes, MSE was
0.008788 versus 0.020156. Among 24 unstable outcomes, it was 0.024716 versus
0.030761. These numbers measure prediction of actual pooled future features
within labeled episodes. The frozen linear classification probes evaluate
endpoint discrimination separately. The raw diagnostic is
`mlp-anchor-validation.json` in the run directory, SHA-256
`573254dadd94d500900c13f7f1f4f2664bff6473acbe1106c1c5a6acfe8af308`.

The Transformer also continued its 0.0003 candidate through epoch 36. Its
epoch-12 validation MSE of 0.013176 beat the 0.001 candidate's minimum of
0.013518 and improved by 2.7% from epoch 8. It selected epoch 14 and
replayed MSE 0.013099 and cosine 0.997653 on dense validation, a 52.4% reduction
in error from persistence. Its online training MSE dropped from 0.010910 at
the selected epoch to 0.006346 at epoch 36, while validation MSE rose to
0.014402. The model had 2,372,864 trainable parameters. Its fit took
1,860.8 s from tracker initialization through checkpoint evaluation,
including the first shared-storage pass. [Transformer training curves](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/5ckf2uct)

| Forecast model | Selected epoch at LR 0.0003 | Dense validation MSE | Mean cosine | MSE reduction versus persistence |
| --- | ---: | ---: | ---: | ---: |
| Persistence | 0 | 0.027538 | 0.995052 | 0.0% |
| Pooled MLP | 27 | 0.013646 | 0.997557 | 50.4% |
| Token Transformer | 14 | 0.013099 | 0.997653 | 52.4% |

### Matched validation probes and seal

On the 81 labeled validation episodes at 0.8 s, the final CUDA
forecast MSE was 0.013506 for the MLP and 0.013641 for the Transformer.
Persistence scored 0.023298. The prediction and persistence cosine
values were 0.997580, 0.997554 and 0.995826, respectively. This ranking
of the forecasts differs from the ranking on dense validation.

| Probe at 0.8 s | Balanced accuracy | Average precision | Selected L2 / updates |
| --- | ---: | ---: | --- |
| Current only | 62.7% | 77.7% | 1.0 / 63 |
| Current + actual future | 85.0% | 96.6% | 0.1 / 42 |
| Actual future only | 89.7% | 96.6% | 0.1 / 33 |
| Current + MLP forecast | 66.8% | 81.3% | 1.0 / 38 |
| MLP forecast only | 66.4% | 78.7% | 1.0 / 30 |
| Current + Transformer forecast | 70.5% | 87.1% | 1.0 / 47 |
| Transformer forecast only | 63.6% | 81.2% | 1.0 / 47 |

[MLP combined probe](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/hcbld3h8) · [MLP forecast-only probe](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/uv1kgmeg) · [Transformer combined probe](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/7bbb00uk) · [Transformer forecast-only probe](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/7kvivx95)

The frozen probe selection includes all 20 fitted heads and references
both frozen dynamics states. Its SHA-256 is
`83100e41efd1e6957c10e4d08ced9cf36c9b2b311f83dca24f5c9c57a34eb41c`.
The read-only `selection-freeze.sha256` in the run directory has SHA-256
`e97b7f3805b2e99bca722efd8eab94d5e7f543215f3f491fda2889d657c7796c` and
binds the selections, checkpoints, curves, development predictions and
cache audit before any new test cache was opened. The independent
development check verified both checkpoint choices and all 20 probe
selections and their saved threshold metrics. It independently refit
the four primary-lead probes. The receipt is
`independent-audit/development.log`, SHA-256
`136b7d68f67c06005598a1f97054c434c5ccacef57c1289adae2edaddea975b0`.

## Held-out results

On 60 eligible LIBERO Goal 2 attempts from 24 scenes, adding the Transformer
forecast at the primary 0.8 s cutoff raised balanced accuracy from 59.2%
to 68.1%. The paired gain was **+8.9 percentage points**, with a
95% scene-bootstrap interval of **−3.2 to +19.2**. Average precision changed
from 77.2% to 82.5%, a paired gain of +5.3 points [−4.5, +12.7].
Adding the MLP forecast gave 60.4% balanced accuracy and 74.6% average
precision. Its paired gains were +1.2 [−8.2, +10.7] and −2.6 [−6.4, +1.7]
points. Both architectures' paired intervals include zero at the primary
cutoff. The observed actual-future comparison was stronger at 84.3%
balanced accuracy and 95.8% average precision.
[Held-out W&B run](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/wmmkxnq6)

There were 38 positive and 22 negative test attempts. The no-information
baselines were 50.0% balanced accuracy and 63.3% average precision.
All 2,000 paired bootstrap draws contained both classes. Brackets in
the tables show pointwise 95% scene-bootstrap intervals.

### Balanced accuracy

| Lead | Current only | Current + actual future | Actual future only | Current + MLP | MLP only | Current + Transformer | Transformer only |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 s | 64.2% [52.1, 76.9] | 90.2% [81.7, 96.8] | 83.6% [71.6, 93.9] | 58.0% [45.9, 70.5] | 55.4% [42.2, 67.9] | 62.3% [53.3, 71.4] | 64.2% [52.1, 74.5] |
| 0.4 s | 63.4% [48.7, 76.5] | 82.3% [72.9, 90.8] | 82.4% [74.7, 93.0] | 66.6% [51.9, 78.8] | 57.9% [46.4, 69.4] | 69.1% [57.9, 82.2] | 62.7% [49.1, 75.4] |
| 0.8 s | 59.2% [45.4, 72.1] | 84.3% [74.3, 94.0] | 84.3% [74.3, 96.5] | 60.4% [46.3, 74.3] | 57.5% [42.3, 72.2] | 68.1% [52.2, 81.7] | 67.1% [56.0, 76.7] |
| 1.6 s | 55.5% [44.1, 67.9] | 63.9% [49.8, 76.8] | 69.4% [55.7, 81.6] | 53.2% [41.7, 66.2] | 59.3% [48.0, 69.6] | 59.8% [44.2, 73.2] | 63.2% [47.3, 76.7] |
| 2.0 s | 50.0% [50.0, 50.0] | 65.4% [52.2, 78.6] | 57.1% [45.4, 69.5] | 50.0% [50.0, 50.0] | 60.0% [46.6, 74.2] | 50.0% [50.0, 50.0] | 56.2% [42.3, 70.4] |

### Average precision

| Lead | Current only | Current + actual future | Actual future only | Current + MLP | MLP only | Current + Transformer | Transformer only |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 s | 76.9% [65.6, 90.7] | 97.6% [94.7, 99.6] | 96.2% [90.1, 99.4] | 78.2% [67.8, 89.4] | 75.6% [62.5, 88.5] | 80.9% [67.5, 92.6] | 81.0% [68.9, 93.2] |
| 0.4 s | 82.1% [69.3, 93.0] | 93.1% [85.1, 99.5] | 89.9% [80.9, 99.2] | 84.0% [72.6, 93.9] | 77.1% [63.6, 88.8] | 82.5% [67.3, 94.4] | 77.0% [69.5, 90.6] |
| 0.8 s | 77.2% [67.9, 90.6] | 95.8% [89.4, 99.7] | 94.8% [86.8, 99.9] | 74.6% [67.0, 89.2] | 68.5% [52.6, 86.2] | 82.5% [71.3, 92.5] | 82.9% [72.3, 91.7] |
| 1.6 s | 74.8% [64.3, 89.0] | 79.8% [65.5, 92.1] | 84.0% [74.5, 94.8] | 79.0% [69.1, 90.2] | 80.1% [66.6, 92.3] | 78.0% [63.8, 91.5] | 77.6% [61.3, 95.6] |
| 2.0 s | 63.3% [48.6, 77.4] | 78.5% [62.8, 91.7] | 72.8% [58.5, 88.2] | 63.3% [48.6, 77.4] | 74.3% [58.2, 90.9] | 63.3% [48.6, 77.4] | 78.8% [67.8, 89.4] |

### Paired differences versus current only

Each column adds the indicated future representation to the current
feature. Values and intervals are in percentage points. The paired
forecast intervals for both metrics include zero at all five leads.

| Lead | MLP BA | Transformer BA | Actual future BA | MLP AP | Transformer AP | Actual future AP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 s | -6.2 [-15.6, +1.8] | -1.9 [-11.0, +7.9] | +26.0 [+8.3, +41.2] | +1.4 [-5.0, +6.3] | +4.0 [-5.3, +12.4] | +20.7 [+7.3, +31.5] |
| 0.4 s | +3.2 [-8.0, +14.3] | +5.7 [-6.3, +19.9] | +18.9 [+3.4, +35.3] | +1.9 [-4.7, +9.9] | +0.3 [-7.9, +6.9] | +11.0 [+0.9, +22.6] |
| 0.8 s | +1.2 [-8.2, +10.7] | +8.9 [-3.2, +19.2] | +25.1 [+9.1, +40.9] | -2.6 [-6.4, +1.7] | +5.3 [-4.5, +12.7] | +18.5 [+4.6, +27.5] |
| 1.6 s | -2.3 [-12.6, +6.7] | +4.3 [-9.8, +16.1] | +8.4 [-4.3, +19.9] | +4.2 [-1.1, +8.7] | +3.2 [-5.3, +8.6] | +5.0 [-8.4, +16.3] |
| 2.0 s | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +15.4 [+2.2, +28.6] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +15.1 [+4.3, +27.4] |

At 2.0 s, the current-only and both current-plus-forecast probes selected
zero updates and L2 1.0 on validation. Their weights, biases, logits and
thresholds were all zero. Each predicted positive for every test sample,
which gives 50.0% BA and prevalence AP. The 60 test current RGB clips
had 60 distinct hashes and 60 distinct pooled vectors at this lead. The
forecast-only and actual-future arms selected nonzero updates and
produced 60 distinct logits each.

### Forecast error against the actual future embedding

Both forecasts reduced MSE relative to persistence at all five test
leads. At 0.8 s, both reduced MSE by 43.2% and gave nearly identical
mean cosine and MSE, while the corresponding linear probes had
different point estimates. Forecast error in pooled feature space
and placement discrimination measure different properties.

| Lead | Persistence MSE | MLP MSE | Transformer MSE | Persistence cosine | MLP cosine | Transformer cosine |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 s | 0.024995 | 0.013290 | 0.013543 | 0.995541 | 0.997631 | 0.997580 |
| 0.4 s | 0.023758 | 0.012946 | 0.012821 | 0.995755 | 0.997689 | 0.997709 |
| 0.8 s | 0.024775 | 0.014083 | 0.014082 | 0.995556 | 0.997470 | 0.997471 |
| 1.6 s | 0.042044 | 0.012527 | 0.012495 | 0.992397 | 0.997739 | 0.997750 |
| 2.0 s | 0.047328 | 0.011012 | 0.010929 | 0.991407 | 0.998004 | 0.998023 |

### Audit and artifacts

The test plan, cache audit and cache checksum bundle had SHA-256
`c9747397ec7c39c328d1061eb4eb82e9836491eca3ce11956d866210854713c1`,
`363e9b9be133652224260e569dbe3e3ac39515449116c3ff6e5574c2f55a4b38`,
and `3ffe783493694d2055a398d50a92e7b2342dfaec7f3dabd49653a5551ab27167`,
respectively. The test cache audit matched all 600 current and future
RGB clips to the original oracle. The scorer verified the frozen
development bundle, matched held-out membership and reused the exact
three oracle control logits and thresholds. It regenerated the original
bootstrap control curves exactly. The independent held-out audit
reconstructed the fixed logits, all 35 absolute metric rows, all
30 pairs of metric differences, the 2,000 shared scene draws and
the prediction-versus-persistence errors.

The key artifacts in the server run directory are listed below.

| Artifact | SHA-256 |
| --- | --- |
| `scored/results.json` | `ddbb54c088c3c4acbfa8e72665416fb057e67d9e1a390b37d25ce2765779de29` |
| `scored/predictions-and-bootstrap.npz` | `ca0ae9b80d5d1e307ee7af3dc8fdb034d302ac4fe1864bb6fb28cc1edb267a34` |
| `independent-audit/held-out.json` | `54f2bce18f9c26b5e74d7b74bf3644026a81a0dedb33c9487be8037926a3ae2b` |
| `result-freeze.sha256` | `ec936cf4d5f386c57ca2699c6a4805596083a10c658805de23ce16356c801366` |

The `figures/` directory contains `dynamics-fit-curves`,
`dynamics-test-curves` and `dynamics-paired-gains` as PNG and vector PDF.
Shaded regions on the absolute curves and vertical bars on the paired
curves show pointwise 95% scene-bootstrap intervals. The gray vertical
band on the paired curves marks 0.8 s. All three PNGs reproduced byte for
byte in a separate render, and the three PDF pages were rendered and inspected.
All four fitting and scoring
launcher receipts recorded success. After scoring on December 9 at
20:23 UTC, both bumbershoot2 devices were idle and their host and project
locks were independently reacquired and released for verification.

### Limits

These are exploratory results from a single simulation task and one
seed. The earlier oracle used these same test scenes and motivated this
follow-up. The primary classification result conditions on an observed
release and complete video clips. An application would need a causal way
to set the cutoff, and the eligible classifier scores cover 60 of the
150 assigned test attempts. Dense fitting includes unobserved releases
and weights each window equally. The actual-future controls at 0.2 and
0.4 s include frames from the endpoint stability window. At 0.8 s the
actual-future clip ends at release +1.2 s, before that window opens.
The bootstrap intervals describe sampling uncertainty across observed
scenes for fixed selected models. Independent data and repeated fits
would be needed to measure generalization across scene collections and
fitting variation.
