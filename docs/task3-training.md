# Task 3 streaming training

Run from the repository root with the locked training environment. Expose one
allocated GPU via CUDA_VISIBLE_DEVICES and export WANDB_API_KEY. The default is
online tracking in cv-final-project/libero-forecasting. Use --wandb offline or
--wandb disabled for local checks. Use --extra cpu and --device cpu on CPU.

Each encoder manifest has one JSON line per rollout. Required fields are
episode_id, scene_id, split (train, val or validation, test), frames including
reset and terminal, fps (20), first_success_frame (zero-based or null), and path
to an NPZ relative to the manifest. The embeddings array contains one 1024-wide
float vector for every complete group of 16 frames, starting at frame zero.
The DINO control uses the final image of each group. Include encoder (vjepa2 or
dinov2), model revision, video_sha256 and NPZ sha256 in production manifests.
Keep any partially observed final clip out of the embeddings. Its frames still
count towards event follow-up.

Use all training scenes. Freeze both manifest versions, the split, run settings
and run budget before launching. For the eight video variants use mlp, rnn,
gru and transformer with --weight 0 and a fixed positive auxiliary weight.
Use dinov2 with mlp and --weight 0 for the ninth fit. Each run needs a fresh
directory. This example uses a residual coefficient of one.

```sh
uv run --project training --locked --extra cu128 python -m cv_final_project.task3_train fit \
  --manifest outputs/cache/vjepa/manifest.jsonl --encoder vjepa2 --backbone gru \
  --weight 1 --seed 2026 --device gpu --output outputs/task3/gru-residual
```

Each batch contains complete right-padded trajectories. State resets at each
trajectory. At each cutoff the event is first success in the following 60
frames, including the horizon endpoint. Censor insufficient follow-up without
success and cutoffs at or after success. BCE positive weight equals eligible
training negatives divided by positives. Residual MSE averages all available
pairs at 1, 2 and 3 clips ahead, including pairs with censored classification
labels. Persistence copies the current embedding. Skill is one minus the ratio
of model MSE to persistence MSE and is omitted for zero persistence error.

Defaults use one seed (2026), width 256, depth one, dropout 0.1, four attention
heads and four memory tokens. Parameter counts vary and are recorded. AdamW
uses learning rate 0.001, batch size 32 trajectories and up to 100 epochs.
Select the first maximum validation AP checkpoint, stopping after 12 epochs
without improvement. Epoch classification diagnostics use a 0.5 threshold.
For final metrics select the highest validation threshold maximizing balanced
accuracy separately for each model and the Laplace-smoothed elapsed-time
baseline. Weighted BCE scores may need calibration for use as probabilities.

After freezing selections, run held-out evaluation separately. It restores the
selected checkpoint on CPU and reuses validation thresholds. Pass the same
manifest and preserve the original selection directory.

```sh
uv run --project training --locked --extra cpu python -m cv_final_project.task3_train test \
  --manifest outputs/cache/vjepa/manifest.jsonl --fit outputs/task3/gru-residual \
  --output outputs/task3/gru-residual-test
```

Fit writes validation metrics and test writes held-out metrics. Both include
eligible predictions by episode and cutoff, precision-recall CSVs, metrics and
configuration provenance. Join predictions with the manifest by episode for
scene-grouped uncertainty estimates. Retain the input caches and Git revision.
The primary metric is window average precision on this single task.

## Frozen nine-fit production protocol

Use the merged paired production caches from the Task 3 collector with 200
distinct scenes and five attempts per scene. Scenes 0–139 train, 140–169
validate and 170–199 test. Include all noise levels and outcomes. Exclude the
ten calibration scenes. The launcher checks that the two manifests describe
identical trajectories and writes their hashes, collection plan, encoder
revisions, training commit, widths and variants to plan.json before fitting.
Keep the working tree clean and use that same revision through evaluation.

| Input | Backbone | Width | Depth | Residual coefficient |
|---|---|---:|---:|---|
| DINOv2 | MLP | 384 | 2 | 0 |
| V-JEPA 2 | MLP | 384 | 2 | 0 and 1 |
| V-JEPA 2 | RNN | 288 | 2 | 0 and 1 |
| V-JEPA 2 | GRU | 128 | 2 | 0 and 1 |
| V-JEPA 2 | Memory Transformer | 128 | 2 | 0 and 1 |

Use the remaining defaults above. The widths approximately match inference
backbone parameter counts. Auxiliary head sizes vary with width. Use single
GPU float32 training, full trajectories, no gradient accumulation and no
encoder updates. Limit to nine fits, each at most 100 epochs, seed 2026.
Pool all eligible windows within Task 3. Report AP and paired AP differences
for residual versus classification and memory versus video MLP. Report
elapsed-time and image baselines, validation-threshold metrics, and per-offset
skill against persistence. Interpret findings as exploratory single-seed
results. The image comparison also changes pretraining. Keep all nine
validation selections fixed before opening test metrics.

From the clean repo root in an allocated worker with its device lease held,
use a fresh output directory. Both commands use the same frozen source.

```sh
uv run --project training --locked --no-sync python scripts/task3_matrix.py fit \
  --cache ~/cv-task3-cache/outputs/production --output outputs/production
uv run --project training --locked --no-sync python scripts/task3_matrix.py test \
  --cache ~/cv-task3-cache/outputs/production --output outputs/production
```

Use --only vjepa-gru-1 (or another listed variant name) for an individual
worker. Initialize plan.json once before launching concurrent workers.
A failure in one variant leaves other variants eligible. Keep failed outputs
and move them aside before retrying that variant. The separate --pilot mode
uses disposable calibration splits, two epochs, and disabled W&B.
