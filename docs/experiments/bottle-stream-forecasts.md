# Forecasted embeddings for continuous bottle events

## Protocol frozen before fitting

How much of the [two-second oracle gain](bottle-stream-pilot.md) survives
when a current clip is the only visual observation? Keep the same global
FP32 target, label rules, clip stride and 33,043 matched training windows
(700 scenes) and 1,429 validation windows (30 scenes). No test data.
Forecast only on the same preterminal examples used by classifiers.
Standardize using the training current distribution and predict the residual.
The copy control predicts zero change.

- Residual MLP with two 512-unit GELU layers.
- Transformer with two pre-norm layers, four heads, width 128 and position
  embeddings over a global token and 16 current spatial tokens. Include a
  direct 4×4 grid MLP control, since this input retains spatial information.
- Conditional VAE with width 256 and 16 latents. Add 0.01 times summed
  posterior-to-prior KL to reconstruction MSE. At inference average 16 prior
  draws with fixed noise seed 20261215. The posterior only runs in training.
- Guided residual MLP with unit-weight KL from the frozen D7 distribution
  on real pairs to its distribution on forecast pairs, plus MSE.

Each fit uses seed 2026, CPU, AdamW, batch 256, learning rate 0.0003,
weight decay 0.01 and 20 epochs. Select the earliest minimum validation
forecast MSE. Freeze it, then fit the pilot classifier on current plus predicted
features with the pilot inverse-frequency loss and earliest maximum validation
macro-F1. The direct grid uses the same classifier settings. Also substitute
the predictions into the exact frozen oracle. Check its true-future decisions
against all 1,429 archived predictions before training. Primary comparison is
fresh classifier window macro-F1 against D4 current-only. Report paired 95%
percentile intervals from 2,000 scene bootstrap draws, seed 2026, for fixed
selections. D6 controls duplicated inputs. D7 gives the reference gain.
Validation selection, shared training rows between stages and a single seed
limit inference. No multiple-comparison correction.

## Reproduction

Use commit `7b9a4710bac04b295c14e556d626ce4ca778515c` with the pilot training
environment on Floodcity, torch 2.11.0+cu128 on CPU, NumPy 2.5.5 and W&B
0.31.2. The runner pins the SHA-256 digests of the labels, validation
predictions, teacher and pooled manifest. Feature payloads are checked
against that manifest. Use fresh output paths for each run. The original
jobs ran in independent tmux sessions on the shared CPU host.

```bash
cd ~/cv-bottle-stream-forecasts
set -a
source ~/cv_final_project/.env
set +a
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-lightning-cu128" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_DISABLE_CODE=true WANDB_CONSOLE=off WANDB_ENTITY=cv-final-project; uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"; run(){ "$uv" run --project training --locked --no-sync python -u "$@"; };
pilot=/millcreek/home/sunil/cv-bottle-stream-pilot/outputs/pilot
pooled=/millcreek/home/sunil/cv-bottle-raw-cache/outputs/v1/pooled
for kind in mlp transformer cvae guided grid; do
    run scripts/bottle-stream-forecasts.py "$kind" "$pilot" "$pooled" "outputs/$kind"
done
```

As a diagnostic, replay the original validation cohort through frozen
D7 with the current embedding in both input slots. This differs from D6,
which was trained with duplicated inputs.

```bash
run - <<'PY'
from cv_final_project.bottle_stream_transfer import load_oracle
from cv_final_project.bottle_stream import stream_classification_metrics
import torch,numpy as np
from pathlib import Path
base=Path('/millcreek/home/sunil/cv-bottle-stream-pilot/outputs/pilot')
v=np.load(base/'fit-validation-predictions.npz')
ix=np.load(base/'labels.npz')['current'][v['row']]
o=load_oracle(base/'D7.pt')
x=(torch.from_numpy(np.load('/millcreek/home/sunil/cv-bottle-raw-cache/outputs/v1/pooled/global.npy',mmap_mode='r')[ix])-o.mean)/o.scale
print(stream_classification_metrics(v['target'],o(x,x).argmax(1).numpy()))
PY
```

With the plotting script from this PR, run the following on the same
outputs, or copy only the JSON, JSONL and validation NPZ files locally
using the same directory structure.

```bash
uv run --no-project --with matplotlib==3.11.2 python scripts/plot-bottle-stream-forecasts.py "$pilot" outputs
```

The replay checks membership, confusion matrices, score differences and
checkpoint choices. It generates comparison and classifier-loss figures in
PNG and PDF. For the CVAE, train reconstruction uses a posterior sample and
validation uses the prior mean estimate. The reported training MSE at the
selected checkpoint uses the same inference path as validation.

## Results

All scores below use 1,429 development validation windows. MSE is per
standardized feature. F1 is macro-averaged over continue, fail and complete
in percent. Intervals measure the fresh classifier change from current only
in percentage points. The grid classifier uses spatial features directly.

| Method and run | Forecast epoch | Val MSE | Classifier epoch | Train F1 | Val F1 | Frozen D7 F1 | Val balanced accuracy | Failure recall | Change vs D4 [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Residual MLP](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/wlby9m8v) | 10 | 0.4249 | 7 | 88.94 | 80.74 | 80.01 | 81.71 | 65.62 | +0.15 [-1.60, +1.86] |
| [Spatial Transformer](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/jz7eanee) | 13 | 0.4305 | 7 | 89.52 | 82.09 | 80.99 | 82.73 | 66.76 | +1.50 [-0.15, +3.25] |
| [CVAE mean](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/6l5hpr90) | 18 | 0.4192 | 7 | 88.14 | 81.17 | 79.94 | 82.01 | 63.64 | +0.58 [-0.97, +2.22] |
| [Oracle-guided MLP](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/qpow4ln7) | 20 | 0.4522 | 10 | 96.02 | 79.33 | 78.62 | 80.56 | 61.65 | -1.26 [-3.90, +1.52] |
| [Direct grid](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/8wnobyum) | — | — | 19 | 99.54 | 80.49 | — | 81.19 | 61.08 | -0.10 [-2.03, +1.75] |

The [original comparisons](bottle-stream-pilot.md) scored 80.59 current only,
80.29 with duplicated current and 94.03 with the actual future. The Transformer
recovered an estimated 11.2% of the 13.44-point gap. It detected 235 of 352
failure windows with 113 false positives compared with 230 and 128 for D4.
These are correlated windows, not distinct interventions or guaranteed
two-second warnings. The paired interval includes zero. The grid control
scored 80.49 but had 99.54 training F1. A direct Transformer using identical
spatial inputs and matched capacity would better isolate forecast supervision.

Copying the current embedding gave MSE 1.1333 and 71.10 frozen D7 macro-F1.
The CVAE had lowest forecast MSE while the Transformer yielded highest fresh
classifier F1. MSE alone does not rank these models by utility. Guided
training showed the largest train-to-validation gap among forecast classifiers.
Its downstream validation loss rose even while training loss fell. Train
forecasts came from the same samples used to fit the predictor, so future
work should test out-of-fold predictions to assess this mismatch.

Artifacts are under `~/cv-bottle-stream-forecasts/outputs/{mlp,transformer,cvae,guided,grid}`
on Floodcity, including JSONL histories, predictions, selected checkpoints,
configs and results. The W&B links above track the original fits. The local
score replay checks every confusion matrix and epoch choice on the saved rows.
