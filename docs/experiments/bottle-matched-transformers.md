# Does forecasting help a matched spatial Transformer?

## Protocol declared before fitting

Compare two training procedures with identical inference architecture and
current visual information. Use the [streaming pilot](bottle-stream-pilot.md)
and [forecast study](bottle-stream-forecasts.md) development cache, labels
and matched 2 s rows. The 33,043 training windows come from 700 scenes.
The 1,429 validation windows come from 30 other scenes. Keep test scenes sealed.
Run seeds 2026, 2027 and 2028 for all three methods, including a fresh run
for the previously reported seed. Check that seed against saved classifications.

- Global current-only baseline with the original 128-unit GELU classifier.
- Direct spatial Transformer trained end to end with weighted classification
  loss. No true future embedding enters this model.
- Two-stage spatial Transformer fitted to predict the global future by MSE,
  frozen, then paired with the same classifier trained on current and predicted
  features. The original D7 substitution is a secondary diagnostic.

Both spatial models consume a global current token and 16 current 4×4 grid
tokens. Both have a width-128 two-layer Transformer with four heads and a
zero-initialized residual readout. Concatenate the current global feature
with the transformed feature. Use training-only normalization, matched
initialization and shuffling, AdamW at 0.0003, batch 256, weight decay 0.01,
20 epochs per stage and 0.1 head dropout. Fit the classifier using inverse
training class frequency weights. Select earliest minimum validation MSE
for the predictor and earliest highest validation macro-F1 for classification.
The two-stage method therefore has an additional pretraining stage. Each
component receives 20 epochs of updates in either procedure.

Primary statistic is the mean paired difference in validation window macro-F1
between forecast and direct spatial models. Also compare with the global
baseline. Use 2,000 paired scene bootstrap draws with seed 2026, resampling
each scene with all its windows and the same draw across methods and seeds.
Report the 2.5th and 97.5th percentiles conditional on selected checkpoints
and the three seeds. Report sample SD across seed estimates separately.
The initial exploratory run influenced the comparison. These validation
intervals omit selection uncertainty and cannot establish test performance.

## Reproduction

Fit revision `715ab463a41e5648d3a9053159e1030f4454740c`. Use a clean checkout on Floodcity,
with the same torch 2.11.0+cu128 CPU environment, NumPy 2.5.5 and W&B
0.31.2 as the pilot. Training lock SHA-256 is
`e551df019d89cb3c744a7c8fd061d56020af8f01283a7b6a5fe4c251652b3664`.
The runner verifies the pilot labels, checkpoint, validation reference and
pooled feature digests. Use a fresh output directory for each run. Original
runs used independent tmux sessions with these arguments.

```bash
cd /millcreek/home/sunil/cv-bottle-matched-transformers
set -a
source ~/cv_final_project/.env
set +a
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-lightning-cu128" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_DISABLE_CODE=true WANDB_CONSOLE=off WANDB_ENTITY=cv-final-project; uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"; run(){ "$uv" run --project training --locked --no-sync python -u "$@"; };
for seed in 2026 2027 2028; do
    for method in current direct transformer; do
        run scripts/bottle-stream-forecasts.py "$method" \
            /millcreek/home/sunil/cv-bottle-stream-pilot/outputs/pilot \
            /millcreek/home/sunil/cv-bottle-raw-cache/outputs/v1/pooled \
            "outputs/$method-$seed" --seed "$seed"
    done
done
```

For analysis use the summary and plotting scripts in this PR. The original
run directories under `/millcreek/home/sunil/cv-bottle-matched-transformers/outputs` contain configs,
checkpoints, validation predictions, W&B logs, epoch histories and results.
Copy config.json, results.json, validation.npz and the JSONL histories from
each directory if analyzing locally. Retain method and seed directory names.

```bash
uv run --locked python scripts/summarize-bottle-stream-seeds.py outputs > outputs/summary.json
uv run --no-project --with matplotlib==3.11.2 python scripts/plot-bottle-stream-seeds.py outputs
```

Use the paired summary for comparisons. The older per-run comparison
field references the original 2026 pilot regardless of run seed.

## Validation results

Seed columns link to W&B and report macro-F1 percentages. The last three columns give mean percentages across seeds.

| Method | 2026 | 2027 | 2028 | Mean ± SD | Balanced accuracy | Failure precision | Failure recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global MLP | [80.59](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/06gjk2i0) | [79.95](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/iapfrxnd) | [79.81](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/evkrv0lz) | 80.11 ± 0.42 | 81.75 | 61.38 | 67.23 |
| Direct Transformer | [80.96](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/a4aefe6c) | [81.53](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/klrxjqu2) | [81.68](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/8lsidagb) | 81.39 ± 0.38 | 82.21 | 63.42 | 70.08 |
| Forecast Transformer | [82.09](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/ya55xshw) | [80.47](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/opfvhkoz) | [80.45](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/n7rzlh73) | 81.00 ± 0.94 | 82.25 | 63.43 | 68.56 |

Forecast minus direct was +1.13, −1.06 and −1.22 macro-F1 points, averaging
−0.39 (paired 95% interval −1.95 to +1.21). Relative to the global baseline
the gain averaged +0.89 (−0.68 to +2.49). Neither interval excludes zero.
The original favorable result against the global baseline is reproducible
but provides little evidence that forecasting adds value once spatial inputs
and model capacity match. These results also cannot establish equivalence.

The direct model showed sharper overfitting. Mean validation weighted
cross-entropy rose from 0.379 at epoch 5 to 0.823 at epoch 20 while training
loss reached 0.052. The forecast classifier rose from 0.383 to 0.440
and its training loss reached 0.159. A frozen backbone reduces the number
of trainable parameters during classifier fitting. This difference cannot
be attributed solely to forecasting. Macro-F1 can stay high even as mistakes
grow more confident. We retained the original macro-F1 selection criterion.

Selected epochs in seed order were 7/15/18 for the MLP, 13/5/18 for direct,
13/10/11 for the predictor and 7/6/13 for its classifier. The 2026 global
and forecast predictions exactly reproduced the earlier validation decisions.
The forecast arm used only current information at inference. All metrics
are for windows in which the first event falls within the next two seconds
or the rollout continues throughout. They do not measure a fixed two-second
warning before failure.
