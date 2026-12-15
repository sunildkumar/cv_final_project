# Bottle representation pilot

Can existing V-JEPA 2 features locate the bottle and gripper in unseen scenes?
Use the [original development cache](bottle-dynamics-cache.md) only, plan
`977583d61305ce9334932d73b6d1419766e3790539f8ae2dfe9cc4ade3717c13`.
Use dense indices from 140 training and 30 validation scenes, 7,309 and
1,485 windows. Do not select by release. Match telemetry at each current
clip's final frame. A window needs a cached +2 s pair, which limits late coverage.

Compare global means, flattened 4 × 4 grids and learned attention over these
16 cells. Average native 8 × 16 × 16 tokens over time and within spatial
cells. Use train-only standardized inputs, a linear or 64-unit GELU readout
and a shared standardized regression MSE plus balanced binary cross-entropy.
Train six CPU arms for 20 epochs each with AdamW, learning rate 0.0003,
weight decay 0.01, batch 128, seed 2026. Use the final epoch for each arm.
Report mean Euclidean bottle error in cm as primary, plus gripper and relative
position, opening, rotation and binary balanced accuracy against training
means and majority classes. Null scores indicate missing class support.
Report window-weighted development results. Do not treat them as test estimates.

Compare current and future cosine before and after subtracting the training
current mean. Pair each validation window with a random other-scene future
using seed 2026 for a control. Check variance and covariance participation ratio.
No new video encoding or training of the backbone is planned.

## Reproduction

On Floodcity the original join ran in `~/cv-bottle-cache-pilot` at
`8a4472ecf885e8f72fc701a12043622ad8e0a930`. The verification and probe checkout
is `~/cv-bottle-cache-probes` at `6e35d281c57976730384f0720fed5d36eec7e18e`.
Use fresh output directories. Use the following shell setup in each checkout.
The existing uv training runtime has PyTorch 2.11.0+cu128, NumPy 2.5.5 and
W&B 0.31.2. CUDA is hidden. Training lock SHA-256 is
`e551df019d89cb3c744a7c8fd061d56020af8f01283a7b6a5fe4c251652b3664`.

```bash
dev=~/cv-bottle-dynamics-cache/outputs/development-a4a47ef.xpIUgI/development
collection=~/cv-bottle-data/outputs/production
aligned=~/cv-bottle-cache-pilot/outputs/aligned
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-lightning-cu128" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 WANDB_DISABLE_CODE=true WANDB_CONSOLE=off WANDB_ENTITY=cv-final-project;
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv";
run(){ "$uv" run --project training --locked --no-sync python -u "$@";
};
```

In the join checkout run

```bash
sha256sum -c "$dev/cache-freeze.sha256"
run -m cv_final_project.bottle_cache_pilot "$dev" "$collection" "$aligned"
```

In the verification checkout run

```bash
run scripts/verify-bottle-probe-inputs.py "$dev/plan.json" "$aligned"
set -a
source ~/cv_final_project/.env
set +a
run -m cv_final_project.bottle_spatial_probes --cache "$aligned/aligned.npz" \
  --output outputs/probes --git "$(git rev-parse HEAD)" --wandb-mode online
```

The first join at fccdbfb stopped on an absolute component difference of
0.00014287. The cache stores FP16 tokens after computing the original mean.
The corrected join retains counts above the original 0.0001 + 0.00001 ×
absolute mean threshold and independently checks every component against
0.0005 × mean absolute token value + 0.00001 for FP16 rounding and reduction.
All three cached arrays per episode and the telemetry are also hashed.

## Alignment and geometry

The aligned NPZ has SHA-256
`66f09931016e50302055e9ad865b133b75236fa243d7e034018abaa620ac11fa`.
All 8,794 keys matched the plan, with 700 training and 150 validation episodes.
776 of 9,005,056 pooled components exceeded the initial strict check, with
maximum difference 0.00041008. All passed the magnitude-dependent rounding
bound. The archived FP32 means are used for global heads. Spatial heads use
bins derived from FP16 tokens. Their precision, parameter counts and pooling
differ, so comparisons measure the entire recipe.

On the 1,485 validation pairs mean cosine fell from 0.99505 to 0.58342 after
centering. The centered other-scene control was 0.02419. Validation feature
covariance had trace 33.06 and participation ratio 11.24 (squared trace
divided by the sum of squared covariance entries). These diagnostics show
a large shared component. Same-scene similarity can still reflect static
geometry. Physical probes measure what we can decode.

Grasped means bilateral contact and at least 3 cm of lift at the clip endpoint.
Tipped means at least 60 degrees from vertical. Supported means target contact
and simulator success. These instantaneous predicates differ from terminal
failure and confirmed stable placement. Positive counts were 774/1,014/646
in training and 184/302/180 in validation, respectively.

## Results

Single seed on 1,485 validation clips from 30 scenes. Distances are mean
Euclidean error in cm, opening is mean absolute error in mm and rotation
is mean geodesic error in degrees. The last three columns are balanced
accuracy in percent. Relative position uses the difference of the predicted
positions. The attention scorer learns spatial weights even with a linear
readout.

| Features and readout | Bottle | Gripper | Relative | Opening | Rotation | Grasp | Tip | Support |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant | 11.33 | 15.21 | 19.09 | 29.81 | 26.73 | 50.0 | 50.0 | 50.0 |
| Global linear | 4.00 | 3.78 | 5.32 | 11.40 | 19.38 | 91.0 | 87.8 | 89.3 |
| Global MLP | 3.57 | 4.19 | 5.42 | 9.27 | 15.63 | 98.2 | 92.6 | 97.8 |
| Grid linear | 3.51 | 5.04 | 6.02 | 12.61 | 16.83 | 95.1 | 92.4 | 95.3 |
| Grid MLP | 3.31 | 4.67 | 5.45 | 9.43 | 13.93 | 97.6 | 94.2 | 99.1 |
| Attention linear | 3.20 | 4.62 | 5.60 | 13.70 | 15.20 | 97.1 | 93.0 | 99.2 |
| Attention MLP | 3.08 | 4.81 | 5.65 | 12.08 | 12.44 | 97.8 | 93.4 | 99.2 |

For the MLP, attention reduced bottle error by 0.49 cm relative to global
pooling (exploratory paired 95% interval 0.26–0.75 cm). We replayed all
primary estimates from saved predictions and resampled 30 scenes with
replacement 2,000 times, weighting windows equally within each replicate,
seed 2026, linear percentile endpoints. This interval omits seed variation
and multiple comparisons. All arms completed 20 epochs. The grid MLP showed
a large fit gap (1.54 cm training vs 3.31 cm validation). Attention MLP
reached 2.05 vs 3.08 cm. Both achieved their lowest observed validation
bottle error at the last epoch. This pilot does not establish convergence.

Keep both global and spatial representations for a matched streaming pilot.
The global linear readout did better on gripper position and relative position.
The probes measure current state. Strong results do not establish anticipation
of failures. The full raw-token Transformer, alternative encoders and future
physical-state probes remain untested here.

[W&B curves](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/ltxkrupj)
and Millcreek artifacts `~/cv-bottle-cache-probes/outputs/probes/` include
the run summary, epoch histories and per-window validation predictions.
The alignment report is at `~/cv-bottle-cache-pilot/outputs/aligned/audit.json`.
To reproduce the post-hoc primary check with this PR's reporting script, run

```bash
uv run --locked python scripts/check-bottle-probe-results.py ~/cv-bottle-cache-probes/outputs/probes
```
