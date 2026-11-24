# S4 single-example fit on frozen V-JEPA 2 embeddings

November 24, 2026. [PR #16](https://github.com/sunildkumar/cv_final_project/pull/16).

## Question and method

Can each forecasting head fit one real cached example, and can we recover the
same prediction after saving and reloading its weights? This is a training
pipeline check before the held-out S5 comparison.

The encoder qualification fixture used one constant-acceleration synthetic
trajectory per split with seed 2026, an 80×80 canvas, and 9 fps. Each trajectory
provided two observed clips (frames 0–63 and 9–72) and a separate future clip
(frames 73–136). The label was the exact XY center at frame 99, three seconds
after the cutoff. The frozen 300M V-JEPA 2 ViT-L checkpoint
`facebook/vjepa2-vitl-fpc64-256` at revision
`b3c1679b7c34d3255ef3547f27c7b226aefab26f` encoded the clips on A100 GPU 0.
Mean pooling over encoder tokens produced one 1,024-dimensional vector per
clip. Only observed embeddings were used as model inputs.

All four models were initialized and fit separately on CPU using the same
training example, `train/000000`, with target `(39.3534, 69.4620)` pixels. The
heads used hidden width 128 and dropout off. The MLP and GRUs used one hidden
or recurrent layer, and the transformer used two layers and four attention
heads. The MLP saw only the latest clip. Both GRUs and the transformer saw two.
The two GRUs shared the same backbone settings and initial XY predictions.

The primary loss was XY MSE on normalized coordinates. The auxiliary GRU also
used the valid future embedding as a masked MSE target with weight 0.1. Each fit
used seed 2026 and a fresh Adam optimizer at 0.003, with at most 300 steps. The
gate required Euclidean XY error ≤0.5 pixels, finite losses and gradients, and
exact agreement after checkpoint reload. The auxiliary fit also required a
decrease in future MSE and nonzero, finite gradients into its future head and
shared GRU backbone.

## Reproduce

Use the tested commit `c640cd65889528e14d9740cbe8925c7d0990743e` in a clean
checkout on `floodcity`. Use uv 0.11.17 and managed Python 3.12.9. The encoder
environment pins torch `2.11.0+cu128`, torchvision `0.26.0+cu128`, and
Transformers `5.22.2`. The run used NVIDIA driver `575.57.08`.

```sh
git fetch origin refs/pull/16/head
git switch --detach c640cd65889528e14d9740cbe8925c7d0990743e
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/encoder-cu128-s4-repro"
uv sync --locked --project encoder-cu128 --managed-python --python 3.12.9
mkdir -p outputs
run=$(mktemp -d outputs/s4-repro.XXXXXX)

# Use the currently approved UUID for physical GPU 0 on floodcity.
encoder-cu128/qualify.sh "$APPROVED_GPU_UUID" "$run"

CUDA_VISIBLE_DEVICES= uv run --project encoder-cu128 --locked --no-sync python \
  -m cv_final_project.synthetic_single_fit \
  --source-manifest "$run/videos/manifest.json" \
  --cache-manifest "$run/embeddings/manifest.json" \
  --output "$run/single-fit" --train-index 0 --seed 2026 \
  --learning-rate 0.003 --max-steps 300 --tolerance-px 0.5 --aux-weight 0.1
```

The guarded encoder command generates the six paired video files and emits
`qualification.json`. The CPU command emits `single-fit/report.json` and a
checkpoint for each passing model. See the [encoder environment notes](../../encoder-cu128/README.md)
for setup and reservation details. The original reports are under
`~/cv_final_project/outputs/encoder-cu128-qualification.DmAzIx/` on `floodcity`.
For that run, the source manifest SHA-256 was
`88b521bfbe13905464bfcfbce2125c5ec1b193cf5756899875492b0b69fc81d0` and the cache
manifest SHA-256 was
`fa93eaeec5e8c941510c88e2773d0542e4dc21114aaefcd0fa131989b23c892d`.

## Results

The A100 encoded all nine clips. Wall time was 45.29 seconds including checkpoint
resolution and loading. PyTorch peaked at 1.68 GiB allocated and 1.95 GiB reserved.
The cache held finite `[2,1024]` observed and `[1,1024]` future values with a valid
future mask for all three trajectories.

| Model | Initial XY error (px) | Final XY error (px) | Final normalized XY MSE | Steps | Exact reload |
| --- | ---: | ---: | ---: | ---: | --- |
| Current-clip MLP | 84.581 | 0.312 | 7.782e-6 | 80 | Yes |
| Causal GRU | 60.087 | 0.425 | 1.447e-5 | 29 | Yes |
| GRU with future prediction | 60.087 | 0.396 | 1.254e-5 | 29 | Yes |
| Causal transformer | 144.829 | 0.261 | 5.438e-6 | 68 | Yes |

All four passed. The auxiliary MSE fell from 6.204 to 0.280. At the first step
the auxiliary gradient norms were 0.523 in the future head and 0.810 in the
shared GRU backbone.

## Limits

These are train errors on one example. A head can memorize one target through
its output biases, so the table does not rank the architectures or establish
generalization. Validation and test were encoded for the cache check and were
not used for fitting or scored. The run saved initial and final losses locally.
It did not record per-step losses or create any W&B curves.
