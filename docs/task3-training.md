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
