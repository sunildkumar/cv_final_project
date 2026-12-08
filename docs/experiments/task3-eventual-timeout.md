# Early forecasting of eventual Task 3 timeout

## Frozen protocol

At each of the first twelve 16-frame clip boundaries, predict whether the
rollout will reach the 520-step limit without simulator success. Timeout is
positive. Every episode remains active through frame 191. The earliest and
latest predictions use frames through 15 and 191 (0.75 and 9.55 s at 20 Hz).
This target measures eventual noncompletion within the policy budget.
A positive label can include recoverable situations.

Use the exact paired cache identities, scene assignments, nine architectures,
widths and training hyperparameters in the [completion report](task3-streaming-production.md).
The cache manifests remain frozen. All 700 training trajectories contribute
12 classification examples each. The 227 timeout episodes contribute 2,724
positive examples and 473 successful episodes contribute 5,676 negatives.
Weight positives by 473/227 in BCE, giving each class total nominal weight
5,676. Validation has 49 timeouts among 150 episodes. Test has 50 among 150.

Each model receives at most the first 12 embeddings. State resets at episode
boundaries. Residual variants add unit-weight embedding MSE from these same
12 prediction origins to available targets one, two and three clips ahead.
Later embeddings can serve as targets only. Availability differs by outcome
because recording stops at success. The table gives valid pairs in offset
order. Each row's maximum per offset equals 12 times its episode count.

| Split | Outcome | Episodes | +0.8 s | +1.6 s | +2.4 s |
|---|---|---:|---:|---:|---:|
| Train | Success | 473 | 5660 | 5481 | 5158 |
| Train | Timeout | 227 | 2724 | 2724 | 2724 |
| Validation | Success | 101 | 1208 | 1164 | 1095 |
| Validation | Timeout | 49 | 588 | 588 | 588 |
| Test | Success | 100 | 1195 | 1154 | 1080 |
| Test | Timeout | 50 | 600 | 600 | 600 |

Select the first checkpoint maximizing the arithmetic mean of validation AP
at frames 15, 63, 111, 159 and 191. Stop after 12 epochs without improvement
or 100 epochs. Choose the highest validation threshold maximizing balanced
accuracy separately at each cutoff. Freeze all selections before scoring
test. Report AP, AUROC, prevalence, count and balanced accuracy by cutoff.
The train-only elapsed-time lookup is constant within a cutoff, giving AP
equal to prevalence and AUROC and balanced accuracy of 0.5. Pooled metrics
remain available as diagnostics. This is one seed (2026) on one task.

## Reproduction

From a clean checkout expose the assigned GPU and export W&B credentials.
Workers can shard with --only after the first worker writes plan.json.

```sh
uv sync --project training --locked --extra cu128
export OMP_NUM_THREADS=2
cache=~/cv-task3-cache/outputs/production
uv run --project training --locked --no-sync python scripts/task3_matrix.py fit --target timeout --cache "$cache" --output outputs/timeout
uv run --project training --locked --no-sync python scripts/task3_timeout_audit.py outputs/timeout "$cache/vjepa/manifest.jsonl" --freeze-selections
uv run --project training --locked --no-sync python scripts/task3_matrix.py test --target timeout --cache "$cache" --output outputs/timeout
uv run --project training --locked --no-sync python scripts/task3_timeout_audit.py outputs/timeout "$cache/vjepa/manifest.jsonl"
```
