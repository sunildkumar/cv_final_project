# Detecting visible failure onset during Task 3

## Frozen question and labels

Can a causal video monitor recognize that a breakdown has already occurred?
The reference onset is a provisional Gemini judgment from the entire failed
rollout. No human verification is claimed. Simulator successes remain negative
throughout. Exclude unresolved timeouts from this experiment. On resolved
timeouts the label changes permanently to one at the first clip cutoff at or
after the supplied onset. The frame threshold is ceil(20 × onset seconds),
with zero shift. Every complete 16-frame clip ending before the terminal frame
is eligible. Model inputs stop at each scored cutoff. The online score can
fall after a crossing.

Use the same [nine architectures, scene splits, paired cache hashes and
training settings](task3-streaming-production.md). Seed 2026, batch 32
whole trajectories, AdamW at 0.001, dropout 0.1. For class c, divide half
the total classification loss mass equally among episodes containing c,
then equally among their eligible c clips. Equivalently each clip has
weight N/(2 N_c n_ec), where N is the episode count, N_c counts episodes
with c and n_ec counts clips of c within episode e. Divide each batch sum
by batch episode count. This balances both classes and trajectories within
class. An episode with both classes contributes to both groups. Auxiliary
variants add unchanged unit-weight MSE over available next 1–3 clip targets.

Select the first checkpoint maximizing pooled validation window AP. Stop
after 12 unimproved epochs or 100 total. Choose the lowest float64 threshold
keeping any-alert incidence on successful validation episodes at most 5%.
Sort their peak scores descending. Take the next representable number above
the peak at zero-based rank floor(0.05 × success count). Alert on equality
or exceedance. Freeze model and clock thresholds independently before test.

## Alert metrics

Coverage counts resolved failures with any threshold crossing or exceedance
at or after onset, including cases previously above threshold. Strict coverage
requires the first alert to be at or after onset. Premature alert rate counts
any earlier alarm on resolved failures. Successful-rollout false alarm rate
counts any alert on a success. Report both event denominators separately.
Delay runs from the raw annotation time to the first qualifying score.
Misses remain in coverage and deadline denominators, including failures with
no available post-onset clip. The restricted mean caps delays at three seconds
and assigns misses three seconds. Detected-only median excludes misses.

The elapsed-time baseline estimates smoothed training prevalence among
eligible windows at each cutoff. Late windows may reveal that a rollout
survived past typical success times. Also evaluate pooled AP through frame
191, before any episode ends, and average within-time AP equally over
cutoffs with positives and at least one active successful rollout. Clock
scores tie within each cutoff. Predictions, per-episode alerts and matched
cutoff diagnostics are exported alongside metrics.

## Engineering smoke

Use only the 57 annotated training timeouts and successful episodes from
their scenes. Reserve every fifth represented scene in sorted order starting
at index zero for internal validation. Exclude unresolved annotations. Fit
two epochs without W&B or held-out scoring. No smoke result selects a
production architecture or threshold.

## Reproduction

Use an allocated GPU with its lease, set CUDA_VISIBLE_DEVICES to its UUID
and export WANDB_API_KEY. Run from the repository root. We shard the same
commands with --only on bumbershoot1 and bumbershoot2, allowing one worker
to create plan.json before siblings start. CPU scoring restores the selected
weights. The W&B project is cv-final-project/libero-forecasting. Run the
freeze audit before releasing tests. The final audit rechecks the hashes.

```sh
uv sync --project training --locked --extra cu128
export OMP_NUM_THREADS=2
cache=~/cv-task3-cache/outputs/production
labels=~/cv-task3-pilot/outputs/gemini326
uv run --project training --locked --no-sync python scripts/task3_matrix.py fit --target monitor --monitor-smoke --labels "$labels/smoke.jsonl" --cache "$cache" --output outputs/monitor-smoke
uv run --project training --locked --no-sync python scripts/task3_monitor_audit.py outputs/monitor-smoke "$cache/vjepa/manifest.jsonl" "$labels/smoke.jsonl" --smoke
uv run --project training --locked --no-sync python scripts/task3_matrix.py fit --target monitor --labels "$labels/labels.jsonl" --cache "$cache" --output outputs/monitor
uv run --project training --locked --no-sync python scripts/task3_monitor_audit.py outputs/monitor "$cache/vjepa/manifest.jsonl" "$labels/labels.jsonl" --freeze-selections
uv run --project training --locked --no-sync python scripts/task3_matrix.py test --target monitor --labels "$labels/labels.jsonl" --cache "$cache" --output outputs/monitor
uv run --project training --locked --no-sync python scripts/task3_monitor_audit.py outputs/monitor "$cache/vjepa/manifest.jsonl" "$labels/labels.jsonl"
```
