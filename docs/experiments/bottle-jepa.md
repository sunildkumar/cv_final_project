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
0.0003 and weight decay 0.1. Use BF16 autocast for predictor operations
with FP32 parameters, loss and classifier. Freeze each resulting model,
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
failure precision/recall plus validation feature MSE, including persistence.
A scene bootstrap can quantify paired variation across validation scenes,
conditional on this seed and its fitted models. Prior studies assessed
these scenes, and one seed gives no estimate of seed-to-seed variation.

## Reproduction

Run from a pinned checkout with the existing locked encoder and W&B
environments, the pinned model snapshot and cache on shared storage.
Use an admitted GPU and a fresh output directory for each mode. The
qualification uses one full epoch per predictor and per classifier,
then checks finite updates, initialization identity, frozen core integrity
and peak CUDA allocation and reservation below 20 GiB.

```bash
set -e
set -a
source ~/cv_final_project/.env
set +a
export WANDB_ENTITY=cv-final-project WANDB_DISABLE_CODE=true WANDB_CONSOLE=off
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
encoder="$HOME/.local/share/cv_final_project/encoder-cu128-qualification"
training="$HOME/.local/share/cv_final_project/s5-lightning-cu128"
snapshot="$HOME/.cache/huggingface/hub/models--facebook--vjepa2-vitl-fpc64-256/snapshots/b3c1679b7c34d3255ef3547f27c7b226aefab26f"
"$encoder/bin/python" -u -m cv_final_project.bottle_jepa \
  ~/cv-bottle-stream-pilot/outputs/pilot \
  ~/cv-bottle-raw-cache/outputs/v1/pooled \
  "$snapshot" "$OUT" "$MODE" \
  --wandb-site "$training/lib/python3.12/site-packages"
```

The training site packages are a fallback for W&B in build mode. The result
includes `proof.json` in qualification or `results.json` and a W&B URL
in build, plus model states and `s2026.npz` with the matched row IDs,
scene IDs, labels and class probabilities for all arms.

## Run monitoring

- [ ] Confirm the CPU qualification exits successfully at the pinned revision.
  Audit the proof for five head fits, three predictor fits, released mask
  coverage, native API parity, core initialization identity, and frozen versus
  updated core fingerprints.
- [ ] Confirm the existing continuation admits the build using that proof,
  then record its start, W&B URL and first timed training milestones.
- [ ] Confirm the build exits successfully. Verify all fixed epochs, the
  five matched validation arrays and their metrics, the source and data
  identities, and the exact result artifact before reporting scores.

## Results

GPU qualification and assessment pending.
