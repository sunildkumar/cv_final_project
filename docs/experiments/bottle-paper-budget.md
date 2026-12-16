# Does a forecast objective help at a matched training budget?

## Protocol frozen before GPU work

PAPER-05 uses the same [released matched cohort](bottle-matched-transformers.md)
as the [latest-frame control](bottle-paper-controls.md), with 33,043 training
windows from 700 scenes and 1,429 validation windows from 30 disjoint scenes.
The held-out split remains sealed. The raw plan, released pooled index, and
label archive identities are pinned in `bottle_paper_cache.py`.

PAPER-05 tests a forecast objective against equally budgeted supervised
backbone fitting using the real clips and the identical deployed architecture.
Initialize identical direct spatial Transformer backbones within each seed.
In stage one, fit both backbones for 20 epochs, with matched shuffle and batch
size 256. The forecast arm uses MSE on the global embedding at t+40 frames,
standardized by the training current statistics. The direct arm uses weighted
cross-entropy on the horizon label with a temporary identical classifier head.
Take the epoch-20 state for stage one in both arms. Record development
validation MSE or macro-F1 during the corresponding fit. Discard the direct
head, freeze the backbones and train a fresh identical head on current and
transformed features for 20 epochs. Use identical initialization and shuffle
for the two heads, with dropout 0.1. Select the earliest highest validation
macro-F1 in stage two. Both stages use AdamW at 0.0003, weight decay 0.01,
and 130 updates per epoch over 33,043 windows. Train at seeds 2026–2028 and
record step counts, stage-specific trainable parameters, measured stage wall
time, and peak CUDA allocation. The stage-one direct objective uses a temporary
classifier with 262,659 trainable parameters in addition to the 662,272
backbone parameters. Forecast stage one trains the same 662,272 backbone
parameters using the actual future embedding target. Both deployed models
contain 924,931 parameters. Stage two trains only the fresh 262,659-parameter
head. The experiment matches sample and update budgets while the objectives,
target access, stage-one optimizer state size, and measured runtime differ. Compare with archived pipelines descriptively.
The paired 05 fits use CUDA FP32 with TF32 disabled on BS2. A bounded smoke
run takes one training and one validation batch through each stage with both
objectives, verifies the fixed behavior and checks measured capacity.

For the forecast versus direct budget contrast, report macro-F1 across all windows and per seed. Use 2,000
paired bootstrap draws of 30 validation scenes with replacement, RNG seed
2026, with all windows of a scene kept together. Reuse the scene draws across
seeds and arms, average seed-wise deltas before the percentile interval,
and report sample SD across seeds. Results are conditional on selected
checkpoints and reused validation scenes. 
GPU scope is BS2 UUIDs recorded by the launch wrapper, with project and host
locks and an enforced cutoff before 06:55 America/New_York on December 16,
2026. Runs and outputs use unique directories. No paid work, data extraction
outside the matched development cohort, or held-out scores are in scope.


## Reproduction

Fit source `37829dea3df0ca8fb44b5bfe0968a366bc40637f`. Use a clean checkout
on BS2 and a fresh absolute result directory `stage`. Each worker receives
its physical index and UUID from the [latest-frame protocol](bottle-paper-controls.md#reproduction).
With the same pinned training runtime, run in separate tmux panes.
The smoke uses one 256-window training batch and one 256-window validation
batch. A successful run produces classifier validation scores, selected
checkpoint replay, stage histories, and a W&B link.

```bash
bash scripts/bottle-paper-worker.sh "$source" "$gpu" "$uuid" budget-smoke \
    "$stage/$variant-smoke-$seed" "$variant" direct "$seed"
bash scripts/bottle-paper-worker.sh "$source" "$gpu" "$uuid" budget-fit \
    "$stage/$variant-$seed" "$variant" direct "$seed"
```

Set `variant` to `direct-budget` or `forecast-budget`. Use seed 2026 for the
smoke and all three declared seeds for production. The wrapper uses the
shared locked training environment and records the exact host, board,
process, source, and finish status in the distinct worker output.

Run the summary at `b4fba74720eefbb5762c77f9c4ce0f0afed149a5` under
the same training environment.

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/src"
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-lightning-cu128"
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
"$uv" run --project training --locked --no-sync python scripts/summarize-bottle-stream-seeds.py "$stage" \
    --contrast forecast-budget direct-budget
```


## CUDA qualification

At `37829de`, direct ran on BS2 GPU 0 and forecast ran on GPU 1. Both
smokes used seed 2026, one 256-window train update and one 256-window
validation batch at each stage. All losses were finite. The fitted backbones
remained bitwise fixed during head training and both reloaded checkpoints
reproduced their saved validation probabilities bit for bit. The two smoke
jobs exited zero and released their devices before production admission.

| Stage-one objective | Stage-one trainable parameters | Stage-two trainable parameters | Peak allocated bytes |
| --- | ---: | ---: | ---: |
| [Weighted classification](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/pbn2f6wq) | 924,931 | 262,659 | 176,377,856 |
| [Future feature MSE](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/59rd1sd8) | 662,272 | 262,659 | 177,417,728 |


## Validation results

All results use the same 1,429 matched validation windows from 30 scenes.
The seed columns link to W&B macro-F1 curves. Scores and balanced accuracy
are percentages.

| Method | Seed 2026 | Seed 2027 | Seed 2028 | Mean ± SD | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forecast-MSE backbone | [80.86](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/27ue1isk) | [79.85](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/v3tmbn4s) | [80.50](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/prgus38x) | 80.40 ± 0.51 | 82.19 |
| Direct-supervised backbone | [79.89](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/h13wjyc0) | [80.64](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/442mdc2v) | [81.41](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/cl848q2v) | 80.65 ± 0.76 | 80.49 |

The paired difference is in macro-F1 percentage points.

| Contrast | 2026 | 2027 | 2028 | Mean ± SD | Paired 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forecast MSE minus direct supervision | +0.97 | -0.79 | -0.91 | -0.24 ± 1.05 | [-2.31, +1.94] |

The interval accommodates a benefit or a cost from forecast MSE in this
setup. The archived pipelines scored 81.39% mean macro-F1 for direct
end-to-end classification and 81.00% for the two-stage forecast model on
the same windows. Those pipelines used different stage selection or
backbone training rules. Their scores provide context for the two new
controls. [Archived matched Transformer replication](bottle-matched-transformers.md)

Per-class results are means of the three seed scores in percent.

| Method | Class | Windows | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Forecast-MSE backbone | continue | 849 | 88.63 | 82.33 | 85.33 |
| Forecast-MSE backbone | fail | 352 | 62.36 | 68.18 | 65.06 |
| Forecast-MSE backbone | complete | 228 | 86.16 | 96.05 | 90.82 |
| Direct-supervised backbone | continue | 849 | 85.64 | 85.67 | 85.65 |
| Direct-supervised backbone | fail | 352 | 64.02 | 64.58 | 64.26 |
| Direct-supervised backbone | complete | 228 | 92.87 | 91.23 | 92.03 |

## Budget and verification

Each stage completed 2,600 optimizer updates and 660,860 sample exposures
per fit. The two objectives had identical per-seed train-order digests in
both stages. All six production archives used exactly the same saved
global and grid training normalizers as the fresh real-clip classifier
replays. An independent calculation reproduced selected input dimensions
from training rows. The saved seeds matched the requested seeds, both
backbones and heads changed from their seeded initial state, and the
stage-two freeze and bitwise selected-checkpoint replay checks passed.

Stage wall time includes optimizer updates, validation, and logging.
Feature handoff times cover frozen-backbone materialization before stage two.
Peak memory is the larger recorded allocation across the two training
stages. Mean stage-one wall times were 67.06 seconds for direct and 62.96
seconds for forecast MSE. The forecast arm allocated more memory in
production, including its materialized future targets. Each condition ran
on its own RTX 4090. The timings are observed wall times under this
assignment and concurrent server activity.

| Method | Seed | Stage 1 wall s | Stage 2 wall s | Feature handoff s | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forecast-MSE backbone | 2026 | 64.77 | 9.34 | 0.20 | 2.51 |
| Forecast-MSE backbone | 2027 | 69.79 | 10.95 | 0.18 | 2.51 |
| Forecast-MSE backbone | 2028 | 54.31 | 9.94 | 0.14 | 2.51 |
| Direct-supervised backbone | 2026 | 69.59 | 8.70 | 0.17 | 2.40 |
| Direct-supervised backbone | 2027 | 71.89 | 9.34 | 0.17 | 2.40 |
| Direct-supervised backbone | 2028 | 59.69 | 9.15 | 0.14 | 2.40 |

The result root is
`/millcreek/home/sunil/cv-bottle-paper-controls-results-20261216` on BS2.
Each `direct-budget-<seed>` and `forecast-budget-<seed>` directory contains
both stage histories, configuration, normalization, selected checkpoint,
predictions, W&B metadata, and wrapper receipts. Full paired scores and
audits are in `summary-budget.json`, `audit-budget.json`, and
`audit-normalization.log` at the result root. These are the selected head
epochs and saved prediction identities.

| Method | Seed | Epoch | Validation NPZ SHA-256 |
| --- | ---: | ---: | --- |
| Forecast-MSE backbone | 2026 | 7 | `d9e97e5607bff4db6cb9f753151eb5ca949b56ff6ee1d836be6b6fd1edbe8d62` |
| Forecast-MSE backbone | 2027 | 11 | `67419657957b0f5870fb7640786f48340f3f883da1ba25c665a3b663c94c0c19` |
| Forecast-MSE backbone | 2028 | 12 | `fdf62bdaeec0316bc889c0939eeafab6341034a49756d61bcfc704634f3a4d1c` |
| Direct-supervised backbone | 2026 | 2 | `c04f9222520d03ba6932f8e9200457165e5c83cd722a24b62b1043a6db186682` |
| Direct-supervised backbone | 2027 | 19 | `814be1024ab00721521c5f200e4889107dadfe292ba10c24c0314a283ca29af7` |
| Direct-supervised backbone | 2028 | 10 | `c806da166c904859893cf08daeeee1afd13aed660e6f7e5655e2be33a0bbb637` |

The bootstrap interval is conditional on the selected seeds and reused
validation scenes. No held-out scenes were evaluated.
