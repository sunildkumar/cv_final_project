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
