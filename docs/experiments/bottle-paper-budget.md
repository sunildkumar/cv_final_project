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
