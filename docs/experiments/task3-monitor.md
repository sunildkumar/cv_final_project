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

At revision 33b6567 all nine smoke fits completed. Four of the 57 timeout
annotations had unresolved timing. Internal training had 174 episodes and
3,303 eligible windows (920 positive). Internal validation had 45 episodes
and 865 windows (275 positive). The independent checks reproduced eligibility,
thresholds, onset delays and alerts. The clock alone reached all 12 timed
failures with one alarm among 33 successes, but median delay was 13.15 s and
none were detected within three seconds. This makes delay important when
interpreting apparent coverage.

## Reproduction

Use revision 64cc299 for production and the audits. For exact historical smoke
provenance use 33b6567 for its fit command. Revision 64cc299 adds the audit,
documentation and a test. Raw files live under ~/cv-task3-monitor/outputs on
the shared Bumbershoot filesystem. The collector and encoder manifests match
the completion experiment. Each output plan records their digests and the
annotation digest. Use an allocated GPU with its lease, set CUDA_VISIBLE_DEVICES to its UUID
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

## Provisional annotation coverage

The [annotation workflow](https://github.com/sunildkumar/cv_final_project/pull/49)
produced the provisional reference. The frozen labels.jsonl SHA-256 is
5b968373b4ec9ca08701ff96ef267f6a84c11525325ffe2feed3be28a85d002b.
Of 326 timeout episodes, Gemini supplied usable onset times for 286.
All 674 simulator successes remain eligible. Every resolved timeout has
at least one complete post-onset clip. The 40 unresolved cases are excluded
throughout, so reported coverage is conditional on obtaining an onset.
The annotator could inspect later footage when choosing that onset.

| Split | Successes | Timed failures | Excluded | Negative clips | Positive clips |
|---|---:|---:|---:|---:|---:|
| Train | 473 | 198 | 29 | 9,008 | 4,340 |
| Validation | 101 | 42 | 7 | 1,861 | 962 |
| Test | 100 | 46 | 4 | 1,848 | 1,062 |

## Results

Validation allows at most five false alarms across 101 successful episodes.
Test uses those frozen thresholds. Test success false alarm counts are also
percentages because there are 100 successes. Premature alarms, misses,
coverage and timing use all 46 resolved failures unless marked detected-only.
Any detection and premature alarms can coexist. Prefix AP pools scores through
9.55 s. Matched-time AP gives eligible cutoffs equal weight. Model suffix 1
adds residual prediction. Links lead to the fit and held-out W&B runs.
After inspecting validation delays, we added a descriptive first-alert deadline
count. From alerts.json count failures whose first alert falls in the inclusive
interval from reference onset to three seconds later. This stricter count
disqualifies earlier alerts. It had no role in model or threshold selection.

| Model | Epoch selected / total | Validation AP | Test AP | Prefix AP | Matched-time AP | Threshold | Validation false alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clock | — | 0.8736 | 0.8782 | 0.1946 | 0.5442 | 0.7950 | 5 |
| [dino-mlp-0](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/199z5j7f) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/jeim5jij) | 48 / 60 | 0.9704 | 0.9641 | 0.7596 | 0.7811 | 0.8498 | 5 |
| [vjepa-mlp-0](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/hzpdaha8) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/8xtpy6gn) | 27 / 39 | 0.9794 | 0.9720 | 0.8606 | 0.7934 | 0.8951 | 5 |
| [vjepa-mlp-1](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/rdk7z19v) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/5okan4o3) | 51 / 63 | 0.9810 | 0.9724 | 0.8349 | 0.7990 | 0.9043 | 5 |
| [vjepa-rnn-0](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/akb3015g) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/1g07lbj5) | 26 / 38 | 0.9846 | 0.9769 | 0.8214 | 0.7932 | 0.8704 | 5 |
| [vjepa-rnn-1](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/w0n61bt2) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/ab1q9112) | 30 / 42 | 0.9839 | 0.9792 | 0.8309 | 0.7989 | 0.6597 | 5 |
| [vjepa-gru-0](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/xkheezly) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/qyghax1h) | 42 / 54 | 0.9868 | 0.9798 | 0.8333 | 0.8111 | 0.5201 | 5 |
| [vjepa-gru-1](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/llgtp0uh) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/1govx73r) | 10 / 22 | 0.9816 | 0.9784 | 0.8379 | 0.8000 | 0.7472 | 5 |
| [vjepa-transformer-0](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/e901818u) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/6cyq5aeo) | 17 / 29 | 0.9792 | 0.9740 | 0.8318 | 0.7970 | 0.9337 | 5 |
| [vjepa-transformer-1](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/cdgczoyc) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/ania5m1m) | 46 / 58 | 0.9854 | 0.9774 | 0.8448 | 0.8047 | 0.8891 | 5 |

### Held-out rollout alerts

| Model | Success false alarms | Premature | Detected | Missed | Strict coverage | Any coverage |
|---|---:|---:|---:|---:|---:|---:|
| Clock | 4 | 2 | 46 | 0 | 0.9565 | 1.0000 |
| dino-mlp-0 | 4 | 14 | 46 | 0 | 0.6957 | 1.0000 |
| vjepa-mlp-0 | 6 | 10 | 46 | 0 | 0.7826 | 1.0000 |
| vjepa-mlp-1 | 6 | 8 | 46 | 0 | 0.8261 | 1.0000 |
| vjepa-rnn-0 | 4 | 10 | 46 | 0 | 0.7826 | 1.0000 |
| vjepa-rnn-1 | 4 | 11 | 46 | 0 | 0.7609 | 1.0000 |
| vjepa-gru-0 | 4 | 17 | 46 | 0 | 0.6304 | 1.0000 |
| vjepa-gru-1 | 4 | 10 | 46 | 0 | 0.7826 | 1.0000 |
| vjepa-transformer-0 | 5 | 8 | 46 | 0 | 0.8261 | 1.0000 |
| vjepa-transformer-1 | 4 | 11 | 46 | 0 | 0.7609 | 1.0000 |

### Held-out response time

| Model | Within 1 s | Within 3 s | First alert within 3 s | Median among detections (s) | Restricted mean (s) |
|---|---:|---:|---:|---:|---:|
| Clock | 0.0435 | 0.1304 | 4/46 | 10.9500 | 2.8457 |
| dino-mlp-0 | 0.5000 | 0.8696 | 26/46 | 1.0000 | 1.3283 |
| vjepa-mlp-0 | 0.5000 | 0.8478 | 29/46 | 1.0000 | 1.2924 |
| vjepa-mlp-1 | 0.3913 | 0.8913 | 33/46 | 1.3500 | 1.4837 |
| vjepa-rnn-0 | 0.5000 | 0.8478 | 29/46 | 0.9500 | 1.2728 |
| vjepa-rnn-1 | 0.5652 | 0.8261 | 27/46 | 0.7500 | 1.1978 |
| vjepa-gru-0 | 0.6522 | 0.9130 | 25/46 | 0.5500 | 0.9935 |
| vjepa-gru-1 | 0.5000 | 0.8696 | 30/46 | 0.9500 | 1.2500 |
| vjepa-transformer-0 | 0.1957 | 0.8043 | 30/46 | 1.7500 | 1.7554 |
| vjepa-transformer-1 | 0.5870 | 0.8913 | 30/46 | 0.7500 | 1.1424 |

## Interpretation and limits

The plain GRU led validation AP at 0.9868. Its held-out AP reached 0.9798,
compared with 0.8782 for the elapsed-time lookup. Late survival alone reveals
information because successful episodes end immediately. Through 9.55 s,
before any episode ends, the GRU reached 0.8333 AP versus 0.1946 for time
alone (186 positives among 1,752 clips). The GRU also outperformed the clock
within elapsed times averaged across 31 eligible cutoffs. That average includes
late cutoffs with few surviving successes.

All models and even the clock eventually exceeded threshold on all 46 timed
failures. Latency makes the practical difference visible. The selected GRU
and clock each raised four alarms among 100 successes. Their median delays
to a qualifying post-onset score were 0.55 and 10.95 seconds. The GRU was
above threshold within three seconds on 42 failures, including cases already
alarmed earlier. For a system acting on the first alarm, only 25 GRU alerts
and four clock alerts first arrived within the three-second interval.

The 5% target applies to validation successes. Both video MLPs reached 6%
on test. The GRU raised 17 alarms before the provisional reference onset,
making its fast post-onset delay an incomplete description of intervention
quality. A premature alert could reflect an annotation discrepancy, a visible
precursor or an error. A reviewer would need to inspect those cases.
The clips are 0.8 seconds apart, so reported delays include sampling effects.

This run evaluates agreement with retrospective model annotations on one
task and seed. No human-verified failure timing, causal intervention benefit
or generalization to unresolved cases has been established. Excluding
ambiguous cases can favor easily recognized breakdowns. For the separate
independent checks and plots, see [PR 50](https://github.com/sunildkumar/cv_final_project/pull/50).
