# Task 3 training pipeline qualification

## Question and scope

Can each of the nine streaming configurations fit from the paired calibration
caches, select a checkpoint, restore it and score disjoint pilot scenes? This
is an engineering qualification. The production experiment uses fresh scenes.

## Inputs and reproduction

Use training revision 5fc4bdd with the paired 50-rollout calibration caches
from [encoder qualification](https://github.com/sunildkumar/cv_final_project/pull/45). Collection plan
SHA-256 is 3ff4cd0e81a2c04a43f1ae13ab54dc5b0eefb8366fecba34967f400afe22fde4.
The runner creates separate pilot manifests, leaving the original caches intact.
Scenes 0–5 provide 30 fitting episodes, 6–7 provide ten validation episodes,
and 8–9 provide ten evaluation episodes. The task is success in the next three
seconds. Windows with insufficient follow-up and no success are censored.

From the root on bumbershoot2 with the assigned RTX 4090 exposed, run:

```sh
uv sync --project training --locked --extra cu128
export OMP_NUM_THREADS=2
uv run --project training --locked --no-sync python scripts/task3_matrix.py fit \
  --pilot --cache ~/cv-task3-cache/outputs/pilot-v2 --output outputs/smoke
uv run --project training --locked --no-sync python scripts/task3_matrix.py test \
  --pilot --cache ~/cv-task3-cache/outputs/pilot-v2 --output outputs/smoke
```

Use the widths, depth, label masks, loss, validation selection and seed 2026 in
the [nine-fit protocol](../task3-training.md). The pilot caps each fit at two
epochs and disables W&B. It checks the train-only elapsed-time lookup as well
as persistence for residual heads. Checkpoint reload and scoring run on CPU.
Outputs live on shared storage under ~/cv-task3-train/outputs/smoke. Each
variant includes configuration and cache hashes, CSV metrics and predictions.
The tmux log is ~/cv-task3-train/pilot.log.

## Results and limitations

Validation contains 180 eligible windows and 27 positives. The elapsed-time
lookup alone reaches AP 0.692 on those two scenes. This illustrates why the
production analysis includes the clock control. The pilot has too few scenes
and training epochs for architectural conclusions.

All nine fits and restored evaluations completed. Predictions matched on
episode, cutoff, target and clock score across models. Every metric was finite,
both thresholds matched their validation selections and all residual heads
reported persistence skill at each of three offsets. The pilot evaluation has
220 windows and 23 positives from two other scenes. The large change in clock
AP across these tiny splits illustrates the sampling uncertainty.

| Model | Auxiliary weight | Pilot validation AP | Pilot evaluation AP |
|---|---:|---:|---:|
| Clock | — | 0.6920 | 0.2111 |
| DINO MLP | 0 | 0.2330 | 0.1817 |
| Video MLP | 0 | 0.4597 | 0.3531 |
| Video MLP | 1 | 0.4540 | 0.3503 |
| RNN | 0 | 0.5983 | 0.3864 |
| RNN | 1 | 0.5641 | 0.3724 |
| GRU | 0 | 0.2298 | 0.1877 |
| GRU | 1 | 0.2197 | 0.1905 |
| Transformer | 0 | 0.4071 | 0.3937 |
| Transformer | 1 | 0.3697 | 0.3299 |
