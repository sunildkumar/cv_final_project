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
