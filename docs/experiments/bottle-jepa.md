# V-JEPA 2 predictor transfer to spatial bottle forecasting

## Question

Does initialization from the released vision-only V-JEPA 2 predictor improve
two-second forecasting of video features or downstream event prediction
compared with training the same predictor from random initialization?

## Frozen protocol

Use the [same 2 s matched windows](bottle-fit-audit.md) and [v1 pooled
cache](bottle-continuous-cache.md) as the [spatial diagnostic](bottle-spatial.md).
Fit on 33,043 windows from 700 scenes, then assess against the same 1,429
windows from 30 previously used validation scenes. Keep test sealed. The
4×4 cache already averages the frozen encoder's eight time slices and each
contiguous 4×4 native spatial patch block. Load its row-major cells without
regenerating features. Fit and score standardized target MSE using per-cell
and per-channel standard deviations from current training windows. Supply
the unstandardized cached context to the predictor.

Load `predictor.*` tensors directly from the pinned
`facebook/vjepa2-vitl-fpc64-256` model at revision
`b3c1679b7c34d3255ef3547f27c7b226aefab26f`. Require the model blob SHA-256
to equal `25466aef85727d16546c6cf8c99f12fcfad9cbca8225d45f23685e2e025b786b`
and load its predictor state dict strictly. Use the native 12-layer, 384-wide
predictor blocks and the released mask token at slot 0. The pinned
checkpoint contains 384 nonzero values in that slot and all zeros in the
other nine. All 384 scales in the first block's first normalization differ
from their initialized value of 1. All 1,024 final projection biases are
nonzero. The sparse adapter preserves this state, and the parity check
selects slot 0 in the native API with a scoped input hook. No encoder weights
are loaded or updated by this study. [Model weights and published digest](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256/blob/b3c1679b7c34d3255ef3547f27c7b226aefab26f/model.safetensors)

Supply each pooled cell as a single sparse token at row and column
indices 1, 5, 9, 13 in the native 16×16 spatial grid. Use tubelet 3 for
the center representative of the eight current tubelets and tubelet 23
for the future representative, aligning the sparse positions to the
40-frame clip displacement with two frames per tubelet. Use only the
current encoder features and the released mask token at the 16 fixed
target positions in the predictor forward pass. The future cache appears
in the training loss and scoring. Qualification compares the sparse
implementation against the native Hugging Face masked forward path using
one actual current window. [Pinned Hugging Face model implementation](https://github.com/huggingface/transformers/blob/v5.22.2/src/transformers/models/vjepa2/modeling_vjepa2.py)

The pretraining feature and target distributions differ from this task.
Each sparse input here averages a whole time interval and a spatial
region. The pretrained predictor originally saw individual in-clip
patch tokens and was trained against masked tokens from a teacher encoder
of the same clip. This study forecasts an independently encoded future
clip and compresses the time axis to one representative coordinate per
clip. The frozen arm measures transfer under this adaptation. The
pretraining checkpoint uses a vision-only masked predictor.

Fit all three arms at seed 2026 with a channelwise affine calibration
initialized to identity. For the frozen arm, update the calibration
alone. For the fine-tuned arm, update the calibration and the pretrained
predictor. For the random arm, update the calibration and the same
architecture, with the predictor initialized using the pinned model's
truncated-normal linear initialization, unit LayerNorm scales and zero
mask tokens. Check pretrained arms start from identical core state,
the random core starts from a distinct state, and the frozen core stays
bitwise unchanged. Compare the two trainable cores to isolate initialization
under the same optimization schedule. Compare frozen and fine-tuned as
an adaptation diagnostic that also changes the number of trainable parameters.
Save all initialization and final fingerprints.

Fit the predictor with AdamW, 15 fixed epochs, batch 128, learning rate
0.0003 and weight decay 0.1. The CPU run uses FP32 throughout. The optional GPU path uses BF16 autocast
for predictor operations with FP32 parameters, loss and classifier. Freeze each resulting model,
forecast both splits from current clips only and train the same compact
paired-grid classifier used in the spatial diagnostic. The current control
has a duplicate current grid and the oracle has a real future grid.
Apply the training grid normalization in each head. Fit all five heads
for eight fixed FP32 epochs, batch 256, same AdamW settings, initialization
and shuffle schedule. Predicted classifier inputs for the training
split are in-sample forecasts. Use class weights derived from the
training labels. Record train and validation metrics each epoch and
use the final epochs without validation-based selection.

Primary event metric is window macro-F1. Report balanced accuracy and
failure precision and recall plus validation feature MSE, including persistence.
Use 2,000 paired bootstrap draws of the 30 validation scenes with replacement
at seed 2026. Report percentile 95% intervals for macro-F1 and failure recall for fine-tuned minus random,
fine-tuned minus frozen, and each forecast minus duplicate current. Keep all
windows from each sampled scene together and compute window macro-F1 on each
draw. Intervals condition on seed 2026 and its fitted models. Prior studies
assessed these scenes, and one seed gives no estimate of seed-to-seed variation.

## Reproduction

Run from a pinned checkout with the existing locked encoder and W&B
environments, the pinned model snapshot and cache on shared storage.
Run on Bumbershoot2 with 12 CPU threads at reduced priority. The worker
uses the locked encoder environment and a fallback import path for W&B.
Qualification fits one epoch for each predictor and classifier and verifies
finite updates, initialization identity, frozen core integrity and native
API parity. The GPU-only allocation gate does not apply on CPU.

The current runner also verifies the published `config.json` SHA-256
(`3dec96fe962e94e569182d3a7b9ef0dd74b6b8c89c337a428e43e10d593e70c9`)
before parsing it. The historical run below used the fixed snapshot and
checked its configuration geometry. [Published model configuration](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256/blob/b3c1679b7c34d3255ef3547f27c7b226aefab26f/config.json)

```bash
set -eu
rev=b71bf11447d8c00058cc23b455c9ac9ce38915d3
git checkout --detach "$rev"
mkdir -p outputs
nice -n 10 bash scripts/bottle-jepa-worker.sh outputs jepa "$rev" cpu cpu qualify none
proof=$(sha256sum outputs/jepa-qualify/proof.json | cut -d' ' -f1)
nice -n 10 bash scripts/bottle-jepa-worker.sh outputs jepa "$rev" cpu cpu build "$proof"
```

Artifacts live under `/millcreek/home/sunil/cv-bottle-jepa-b71bf1/outputs`.
Qualification writes `jepa-qualify/proof.json`. Training writes
`jepa-build/results.json`, model states and `s2026.npz` with matched
row IDs, scene IDs, labels and class probabilities for all arms.

## Run monitoring

- [x] Confirm the CPU qualification exits successfully at the pinned revision.
  Audit the proof for five head fits, three predictor fits, released mask
  coverage, native API parity, core initialization identity, and frozen versus
  updated core fingerprints.
- [x] Confirm the existing continuation admits the build using that proof,
  then record its start, W&B URL and first timed training milestones.
- [x] Confirm the build exits successfully. Verify all fixed epochs, the
  five matched validation arrays and their metrics, the source and data
  identities, and the exact result artifact before reporting scores.

## Results

Two earlier GPU attempts on Floodcity stopped before fitting during CUDA
memory initialization or feature allocation.

### CPU qualification

The seed-2026 qualification ran on Bumbershoot2 at reduced priority with
12 CPU threads, from 20:47:35 to 21:20:28 UTC on December 15, 2026
(32 min 53 s, exit 0). Its proof SHA-256 is
`b8cbe84173909c34ae2a613e689b978405956be008cb3ae0354e5c0d9259fd1f`.
All three predictor fits and five classifiers completed one epoch.
On the qualification replay, the sparse and native forward outputs had a
maximum absolute difference of zero, and the active mask contained all
384 expected nonzero entries. The frozen and fine-tuned cores shared an
initial fingerprint. The frozen fingerprint stayed identical and both
trainable cores changed. The frozen arm had 2,048 trainable calibration
parameters, and each trainable core arm had 22,088,064 trainable parameters
including calibration.

An independent read of the pinned labels and qualification probabilities
confirmed disjoint training and validation scene membership, all 1,429
matched validation windows in order, and 849 continue, 352 fail and
228 complete windows on 30 validation scenes. Recomputed loss, macro-F1,
balanced accuracy and failure precision and recall agreed with the five
saved qualification reports. These are one-epoch checks.

### Full build

The continuation started the full CPU build at 21:20:36 UTC with the
same source and exact qualification proof. The duplicate-current head wrote
its epoch-eight checkpoint at 21:22:24 UTC, and the true-future head had
logged seven epochs by 21:24:04 UTC. The build exited 0 at 01:43:41 UTC
on December 16 (4 h 23 min 5 s elapsed).
[W&B run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/0elvk19a)


All scores below use the fixed final checkpoints at seed 2026 on the same
1,429 development validation windows across 30 scenes. The training set
contains 33,043 windows from 700 disjoint scenes. No reserved test access.

| Classifier input | Macro-F1 (%) | Balanced accuracy (%) | Failure precision (%) | Failure recall (%) | Standardized forecast MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Duplicate current | 79.47 | 80.75 | 61.98 | 63.92 | 1.18722 |
| True future | 95.82 | 95.82 | 96.73 | 92.33 | — |
| Frozen V-JEPA 2 with affine calibration | 80.14 | 79.70 | 66.45 | 59.09 | 4.53049 |
| Fine-tuned V-JEPA 2 | 80.85 | 82.55 | 64.10 | 68.47 | 0.47926 |
| Same architecture, trained from scratch | 80.71 | 82.08 | 63.61 | 67.05 | 0.51941 |

| Paired contrast | Macro-F1 change (points, 95% interval) | Failure recall change (points, 95% interval) |
| --- | ---: | ---: |
| Fine-tuned minus scratch | +0.14 (−1.39, +1.52) | +1.42 (−3.16, +6.32) |
| Fine-tuned minus frozen | +0.71 (−1.57, +3.04) | +9.38 (+2.22, +17.15) |
| Fine-tuned minus duplicate current | +1.38 (−0.42, +3.07) | +4.55 (+0.23, +9.27) |
| Scratch minus duplicate current | +1.24 (−0.65, +2.86) | +3.13 (0.00, +6.49) |
| Frozen minus duplicate current | +0.68 (−1.74, +3.16) | −4.83 (−9.88, −0.27) |

Fine-tuning ended with 7.7% lower MSE than scratch, with a larger early
difference. Validation MSE fell from 0.61937 at epoch 1 to 0.47926 at
epoch 15 for fine-tuning, versus 1.23844 to 0.51941 for scratch. The
frozen arm fell from 11.93676 to 4.53049 and still had higher error than
copying. Fine-tuned predictor training MSE fell from 1.05576 to 0.43051.
Its validation MSE changed little late in training and was lowest at
epoch 13 (0.47839). Scratch training MSE fell from 5.48134 to 0.49855.
The fine-tuned and scratch heads both reduced weighted training
cross-entropy from epoch 1 to 8 (0.303 to 0.156 and 0.341 to 0.181).
Validation cross-entropy reached its minimum at epoch 4 for both
(0.346 and 0.343) before rising to 0.413 and 0.392. The reported
checkpoints follow the fixed schedule. [Learning curves](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/0elvk19a)

Pretrained initialization improved point estimates for reconstruction.
The downstream comparison with the same architecture trained from scratch
remains inconclusive on these scenes. Fine-tuned forecasts increased
failure recall relative to current, and their macro-F1 interval included
zero. True future remained 14.97 macro-F1 points above the fine-tuned
forecast. These exploratory intervals are conditional on one seed and
do not account for multiple contrasts.

Read-only replay matched the pinned label row, scene and target arrays,
verified all three 15-epoch predictor and five eight-epoch classifier
histories against the worker log, and reproduced every classification
metric from the saved probabilities. Native parity maximum absolute
difference was zero. The frozen predictor fingerprint remained unchanged
and both trained cores changed. All 2,000 draws had defined failure recall.
The build artifacts are in
`/millcreek/home/sunil/cv-bottle-jepa-b71bf1/outputs/jepa-build` on Bumbershoot2.

- `results.json` SHA-256 `89db6b6d3953f510d0a64da4bdbc8724ec721066b07f2b341840ced55e3f7128`
- `s2026.npz` SHA-256 `766504b6c40862e34cf904f0d823e2b0e65a19ec9bc18709087e0929e867f0b8`
