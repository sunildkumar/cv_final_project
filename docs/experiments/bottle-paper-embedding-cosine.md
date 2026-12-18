# Cosine distance of standardized future embeddings

Do the fitted future embedding predictors reduce directional error alongside
the coordinate-wise MSE reported in the [fit audit](bottle-fit-audit.md)?
Replay the fully fitted selected residual MLP and spatial Transformer on the
same 1,429 matched outer development validation windows from 30 scenes
(849 continue, 352 fail, 228 complete). Include the persistence baseline,
which copies the current global embedding. The [ticket](bottle-paper-embedding-cosine-ticket.md)
was committed before execution.

Each model predicts the standardized 1,024-dimensional global embedding at
exactly `t+40` frames. The Transformer additionally sees the current 4×4
spatial grid. Use the original train-only population means and scales from
all 33,043 matched training windows, the selected checkpoints refitted at
seeds 2026, 2027 and 2028 for 15 epochs, and inference-only eval mode. For
predicted vector $p_i$ and target $z_i$ on window $i$, the distance is
$1-p_i^T z_i/(\|p_i\|_2\|z_i\|_2)$. Calculate in FP64 after the original
FP32 standardization and prediction. Give each window equal weight, then
average the three seed means equally. Distances are dimensionless and range
from zero to two. Zero-norm embeddings are undefined and would cause the
script to fail rather than alter membership. No zero norms occurred. No
models were fitted or changed, no test data were accessed, and no GPU was used.

| Predictor | Mean standardized MSE | Mean cosine distance by seed 2026 / 2027 / 2028 | Mean cosine distance | Seed SD |
| --- | ---: | --- | ---: | ---: |
| Persistence | 1.133343 | .569548 (fixed) | .569548 | — |
| Residual MLP | .414481 | .229720 / .226247 / .229934 | .228634 | .002069 |
| Spatial Transformer | .421179 | .234114 / .228947 / .229113 | .230725 | .002937 |

The MSE means reproduce the published values to four decimal places
(1.1333, .4145, .4212). All six seed-wise MSE checks pass the preexisting
relative tolerance `1e-5` and absolute tolerance `1e-6` against the archived
GPU results. The largest absolute deviation is .00000394 for Transformer
seed 2026. Persistence matched exactly under both archived normalization
artifacts. The replay also checked every archived row, scene and target key;
computed cosine distance for each window; and saved those distances in order.
A CPU fixture for parallel, orthogonal, and antiparallel vectors returned
0, 1, and 2, and the zero-norm policy correctly raised an error.

The fit-audit predictors substantially reduce both MSE and angular distance
relative to persistence. Their mean cosine distances differ by .00209 on the
reused development validation set. These descriptive numbers do not provide
a paired scene-level uncertainty estimate for that difference. They neither
establish a significant ranking between predictors nor measure classification
improvements. The original [fit audit](bottle-fit-audit.md) records those
classification results and uncertainties separately.

## Reproduction

Run source `65b8e2769de89a8cfc66570c09ed562c346ca4c5` in a clean project
checkout on Bumbershoot2 CPU, with the locked training runtime, PyTorch
2.11.0+cu128, NumPy 2.5.5. The archived predictor artifacts were produced
at `c985a2fdf16d04d9517d74b2c2ad97a330626d1c`. MLP trained with width profile
128, depth one, dropout .1, weight decay .01, and learning rate .0003.
Transformer used width 128, depth two, dropout .35, weight decay .1, and
the same learning rate. Both used batch 256 and 15 refit epochs at each seed.
The full checkpoint hashes, archived validation ledger and configuration
hashes are recorded in `results.json`.

```bash
cd ~/cv-bottle-holdout-paper07
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-lightning-cu128"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
"$uv" run --project training --locked --no-sync python -u \
  -m cv_final_project.bottle_embedding_cosine \
  ~/cv-bottle-raw-cache/outputs/v1/pooled \
  ~/cv-bottle-stream-pilot/outputs/pilot \
  ~/cv-bottle-fit-audit/outputs \
  "$PWD/outputs/paper-emb-cos-65b8e27"
```

Results are in `/millcreek/home/sunil/cv-bottle-holdout-paper07/outputs/paper-emb-cos-65b8e27/`.

| Artifact | SHA-256 |
| --- | --- |
| `results.json` | `ba1d7c7f8eac21e4a3deeb63632ab7eca7994e90ed522c11aa35a4ea355b8174` |
| `rows.npz` | `b45a836c9db78592bceddea937c9a431e1648db53f93ff368d1a2c3ecc736b5c` |
| Development `labels.npz` | `ddc860d77396267e76f31ee5fb1efac71f8a89a78974e96b9b64722362d36844` |
| Development pooled index | `7b95873b46fc4aa5c6acbe10a086537087fad8dd8f193c066d7b088229fae49f` |
| MLP training normalization | `09c92a1fce6138c2d2364e175ff5bfd69d75eddf652c63cda5b4d2e9b530d03f` |
| Transformer training normalization | `73193aff9660e514b196759229918bf0f6e3dee201543fd96b45b30a5dfe7c53` |
