# Task 3 encoder qualification

Can the pinned checkpoints produce aligned features from 16-frame clips with
stable results across batch sizes? Does the image path ignore earlier frames?

On Bumbershoot1, two RTX 3090s independently ran source
`a890e17b1bd55f35dc84e3b596a060805b49856e` with encoder-cu128/uv.lock.
The input was the first 32 frames of the original engineering pilot,
`task3-pilot/scene-0000/attempt-0`, video SHA-256
`e5368cf35a61e5932d61a135cb869b8cd34385f9cdb31c7c1afa3dc9aa4a0217`.
The collection team found reset drift in this pilot. Its frames serve only
as a numerical fixture, excluded from training and scientific comparisons.

| Checkpoint | Revision | Largest absolute batch difference (embedding units) |
|---|---|---:|
| facebook/vjepa2-vitl-fpc64-256 | b3c1679b7c34d3255ef3547f27c7b226aefab26f | 0.00002062 |
| facebook/dinov2-large | 47b73eefe95e8d44ec3623f8890bd894b6ea2d6c | 0.00001013 |

Both returned distinct finite float32 vectors of width 1024 for the two
non-overlapping clips. We compared a batch of two against individual inference
with absolute and relative tolerances of 0.0005. Replacing frames 0–14 within
each clip by black left DINO's output within absolute and relative tolerances
of 0.00001. These checks establish basic input compatibility on one example.
They do not measure forecasting quality or validate the full dataset.

## Reproduction

Use the exact source revision, provision the checkpoints and assign an idle GPU.
Each command stops after one fixed pair. Inference uses eval mode without fitting,
random sampling, checkpoint selection or W&B. The pilot collection seed was
900001 and action noise was zero. Raw logs on Bumbershoot1 are
`~/task3-cache-vjepa-qual.log` and `~/task3-cache-dino-qual.log`.

```sh
uv sync --project encoder-cu128 --locked
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
episodes="$HOME/cv-task3-pilot/outputs/pilot"
uv run --project encoder-cu128 --locked --no-sync python -m cv_final_project.task3_cache "$episodes" outputs/pilot vjepa --qualify
uv run --project encoder-cu128 --locked --no-sync python -m cv_final_project.task3_cache "$episodes" outputs/pilot dino --qualify
```

## End-to-end cache check on the corrected scene replay pilot

We then ran both encoders over all 50 calibration rollouts from
[collection PR #44](https://github.com/sunildkumar/cv_final_project/pull/44).
The pilot used collection revision 1e74ddb, ten scene seeds from 900000 through
900900 in steps of 100, and five attempts per scene. These data predate the
change preserving exact gripper magnitudes. Keep the pilot separate from the
production splits.

Using the same source, devices and environment as above, run each command on
its own leased GPU. Extraction stops after validating every receipt.

```sh
episodes="$HOME/cv-task3-pilot/outputs/pilot-v2"
uv run --project encoder-cu128 --locked --no-sync python -m cv_final_project.task3_cache "$episodes" outputs/pilot-v2 vjepa --expected 50 --batch-size 4
uv run --project encoder-cu128 --locked --no-sync python -m cv_final_project.task3_cache "$episodes" outputs/pilot-v2 dino --expected 50 --batch-size 4
```

Each encoder yielded 1,162 complete clip embeddings across the same 50 episodes.
All 100 NPZ hashes matched their manifests. Episode IDs, receipt hashes, frame
counts, first success indices and split tags matched across encoders. Counts
include every full block before downstream label masking.

Bumbershoot1 stores logs at `~/task3-cache-{vjepa,dino}-pilot2.log` and artifacts
at `~/cv-task3-cache/outputs/pilot-v2/{vjepa,dino}/manifest.jsonl`. Manifest
SHA-256 values identify these particular outputs.

- V-JEPA 2 `01e3c879a47dbb7f300a003ac91c8b26cb2ac3cd3395e8eb28870b80d42c4087`
- DINOv2 `2399e3706cd8df483dfa8d4b736f906c1ffe03a499b01d9762a39c6dae2457fb`
