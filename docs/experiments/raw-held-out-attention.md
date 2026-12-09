# Does predicting future tokens help a visual failure monitor?

## Design

Use the [original moderate cohort and raw architecture](raw-token-forecast.md)
and the [bounded follow-up protocol](raw-followups.md). A frozen V-JEPA 2
produces 2,048 vectors per disjoint 16-frame clip. Two attention blocks
read a learned CLS and these vectors. The auxiliary arm adds a shared
tokenwise residual prediction of the exact future clip, trained with MSE
at unit weight unless specified. The classifier consumes no future frames.
Paired arms share initial backbone weights, minibatch order and CUDA RNG
traces on matching hardware. The smaller control removes one block.

Train on all eligible cutoffs with class and episode balancing, including
post-onset inputs. Select the first maximum observed validation pre-onset
AP, then seal the selections and both validation thresholds. Evaluate
observed windows and all active decisions with terminal outcomes carried
forward. Early ranking includes successful and pre-onset windows.
Use the same [held-out warning definitions and five provisional annotations](raw-held-out-horizons.md).
A first crossing earns credit if the reference onset lies strictly after
the crossing and within the scoring horizon. No crossing earns zero.
Actual successful-trajectory alarms use the active validation threshold.
Earlier experiments on these test episodes make this exploratory.

## Primary three-seed result

Predicting future tokens substantially reduced reconstruction error.
Evidence that this improves failure warnings is mixed. All three auxiliary
fits ranked observed early windows slightly better, but their first alerts
were less often timely on average. They also alarmed on fewer successful
rollouts. These are different test operating points.

Use the [primary seal](raw-primary-seal.json). The same 98 timed failures
and 44 successes contribute 3,257 observed or 3,822 active windows.
The primary endpoint is AP on pre-onset and successful **observed** windows.
Active scoring includes near-terminal decisions. Values below show mean
and sample SD across the three matched RTX 4090 seeds. Warnings use the
frozen active thresholds.

| Metric | Raw | Unit auxiliary |
|---|---:|---:|
| Observed pre AP | .518 ± .008 | .532 ± .009 |
| Active pre AP | .442 ± .016 | .458 ± .011 |
| Timely first alerts / 98 | 10.7 ± 1.2 | 9.7 ± 1.5 |
| Timely with ≥0.8 s lead / 98 | 7.3 ± 2.1 | 5.3 ± 3.1 |
| Successful alarms / 44 | 5.3 ± 2.5 | 3.3 ± 0.6 |
| Gaussian timely credit | .119 ± .015 | .093 ± .024 |
| Empirical timely credit | .121 ± .018 | .096 ± .021 |

Observed AP pairs were .515/.523, .513/.541 and .527/.531 in seed order.
The paired gain was .0137. A descriptive interval added after scoring
spans −.0021 to .0301. Active AP improved by .0166 [.0023, .0297].
Hard timely credit changed by −1.0 percentage points [−4.2, 2.0] and
Gaussian credit by −2.6 [−4.5, −.7]. The auxiliary head reduced test token
MSE versus copying by 34.4%, 33.6% and 37.4%. Lower reconstruction
error alone does not demonstrate more useful warning timing.

Shifting every provisional onset by −0.8 / 0 / +0.8 s gave mean raw
active pre AP .401 / .442 / .484 and auxiliary .410 / .458 / .506.
Timely counts were 9.0 / 10.7 / 15.7 and 6.7 / 9.7 / 13.7. Uniform
shifts illustrate sensitivity and cannot capture all annotation errors.

[Per-seed scores and W&B](raw-test-primary.csv) · [Shift sensitivity](raw-test-primary-shifts.csv)
· [All paired intervals](raw-test-final-intervals.csv)

## Weight and scaling controls

These are seed-2026 results. Compare within hardware because CUDA RNG
traces differed across GPU types. The original pooled scaling study has
three seeds. Here each comparison has only one. Timely counts divide by
98 failures and successful alarms by 44.

| Hardware and fit | Observed pre AP | Active pre AP | Timely | Success alarms |
|---|---:|---:|---:|---:|
| 3090 raw, 140 scenes | .511 | .420 | 8 | 2 |
| 3090 auxiliary ×10 | .515 | .427 | 12 | 2 |
| 3090 auxiliary ×100 | .525 | .458 | 8 | 2 |
| 3090 raw, 280 scenes | .579 | .509 | 19 | 5 |
| 4090 raw, 140 scenes | .515 | .460 | 10 | 3 |
| 4090 raw, 190 scenes | .544 | .490 | 17 | 2 |

Increasing the auxiliary coefficient to 100 raised token skill to .407
versus .360 at 10. The active AP gain over matched raw was .037 [−.003,
.076] at 100. Hard timely count was unchanged. Doubling training scenes
improved active AP by .088 [.049, .122], with three more successful alarms.
The one-block 4090 control below differed from its corresponding original
by −.004 active AP [−.037, .032]. Its four timely alerts were fewer than
the original ten.

[Weight seal](raw-weights-seal.json) · [Matched scaling seal](raw-raw_280-seal.json)
· [Weight scores](raw-test-weights.csv) · [Scaling scores](raw-test-raw_280.csv)
· [190-scene scores](raw-test-scaling.csv) · [Weight shifts](raw-test-weights-shifts.csv)
· [Scaling shifts](raw-test-raw_280-shifts.csv)

## Short-horizon and depth controls

[Short-pair seal](raw-short-pair-seal.json) and [shallow seal](raw-shallow-seal.json)
cover three seed-2026 fits. The test set has 30 scenes, 44 successes and
98 timed failures after excluding eight unresolved timeouts. All-active
evaluation uses 3,822 windows. Native observed evaluation uses 3,541 at
1.6 s and 3,257 at 3.2 s. The common window is always 3.2 s.

| Model | Train s | Observed native pre AP | Active native pre AP | Native timely / 98 | Common pre AP | Common timely / 98 | Success alarms / 44 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | 1.6 | .360 | .345 | 10 | .483 | 12 | 5 |
| Auxiliary | 1.6 | .351 | .332 | 13 | .473 | 20 | 4 |
| One-block raw | 3.2 | .533 | .456 | 4 | .456 | 4 | 2 |

The 1.6 s auxiliary predictor reduced validation and test token MSE by
38.3% and 38.1% versus copying current tokens. The auxiliary arm improved
validation observed pre AP (.511 versus .485), but the test difference
reversed. On the common 3.2 s window the active AP difference was −.010
[−.040, .012]. Timely first alerts increased by 8.2 percentage points
[0.0, 16.2]. Gaussian credit increased 8.4 points [1.7, 15.2] and empirical
credit increased 7.1 [−.2, 14.7]. Requiring at least 0.8 s lead left 11
timely auxiliary alerts versus seven raw. These are paired percentile
intervals from 2,000 shared scene draws with seed 2026, conditional on
the selected checkpoints and fixed operating points. They omit retraining
and multiple-comparison adjustment. One seed and uncertainty about event
timing limit interpretation. The shallow control rarely alerted in time.
Its matched comparison appears above.

[Short rows and W&B](raw-test-short-pair.csv) · [Shallow row and W&B](raw-test-shallow.csv)
· [Paired intervals](raw-test-short-intervals.csv) · [Short onset shifts](raw-test-short-pair-shifts.csv)
· [Shallow onset shifts](raw-test-shallow-shifts.csv)

## Reproduction

Use Bash and the locked training environment. The linked follow-up report
gives fit commands and selection revisions. The short and shallow tests ran at
76124bf on RTX 4090, and reporting used b4a56d9. Stored paths are relative
to the Bumbershoot output root below. Use the exact catalog paths and
isolated destinations for replays. Preserve the original artifacts.
Load W&B credentials before scoring and expose the leased GPU only.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2
py=~/cv-task3-token-training/training/.venv/bin/python
root=~/cv-task3-token-training/outputs
manifest=~/cv-task3-tokens/outputs/production/manifest.jsonl
labels=~/cv-task3-moderate/outputs/annotations/labels.jsonl
five=~/cv-moderate-extra/outputs/annotations/five-test-v1.jsonl
for name in short-pair shallow; do
  seal=$root/seals/$name.json
  mapfile -t fits < <("$py" -c 'import json,sys; print(*json.load(open(sys.argv[1])),sep="\n")' "$seal")
  for fit in "${fits[@]}"; do
    "$py" -m cv_final_project.raw_train test --catalog "$seal" --arm "$(basename "$fit")" \
      --manifest "$manifest" --labels "$labels" --output "$(dirname "$fit")" \
      --device gpu --workers 2 --wandb online
  done
done
# Switch the reporting checkout to b4a56d9.
for name in short-pair shallow; do
  seal=$root/seals/$name.json
  mapfile -t fits < <("$py" -c 'import json,sys; print(*json.load(open(sys.argv[1])),sep="\n")' "$seal")
  "$py" -m cv_final_project.raw_horizons "$five" "/tmp/test-$name.csv" --test-catalog "$seal" "${fits[@]}"
  "$py" -m cv_final_project.raw_sensitivity "$seal" "/tmp/test-$name-shifts.csv"
done
"$py" -m cv_final_project.raw_family_intervals "$root" "$five" /tmp/test-short-intervals.csv \
  --catalog "$root/seals/short-pair.json" "$root/seals/shallow.json"
```

For the final ten evaluations, use the same variables. Test inference ran
at 76124bf. The per-family exports used b4a56d9 or its compatible 54852a0
revision. Use 54852a0 for the final combined intervals. Each catalog is
the matching checked-in seal copied byte-for-byte. The final directory
contains exactly seven catalogs covering 33 unique fits. Stage the original
and expanded manifests as described in the linked follow-up report.

```bash
for name in primary weights raw_280; do
  seal=$root/seals/$name.json
  mapfile -t fits < <("$py" -c 'import json,sys; print(*json.load(open(sys.argv[1])),sep="\n")' "$seal")
  for fit in "${fits[@]}"; do
    m=$manifest; l=$labels; workers=1
    if [[ $name == primary ]]; then workers=2; fi
    if [[ $fit == */extra140/raw ]]; then
      src=~/cv-moderate-extra/outputs/merged-140
      m=$src/tokens.jsonl; l=$src/labels.jsonl
    fi
    "$py" -m cv_final_project.raw_train test --catalog "$seal" --arm "$(basename "$fit")" \
      --manifest "$m" --labels "$l" --output "$(dirname "$fit")" \
      --device gpu --workers "$workers" --wandb online
  done
done
# Switch the reporting checkout to 54852a0.
for name in primary weights raw_280; do
  seal=$root/seals/$name.json
  mapfile -t fits < <("$py" -c 'import json,sys; print(*json.load(open(sys.argv[1])),sep="\n")' "$seal")
  "$py" -m cv_final_project.raw_horizons "$five" "/tmp/test-$name.csv" --test-catalog "$seal" "${fits[@]}"
  "$py" -m cv_final_project.raw_sensitivity "$seal" "/tmp/test-$name-shifts.csv"
done
"$py" -m cv_final_project.raw_family_intervals "$root" "$five" /tmp/test-final-intervals.csv \
  --catalog "$root"/seals/*.json
```

The execution agent matched all 33 test runs to W&B. The 200 original
paired interval rows were independently reconstructed. Native observed
interval rows were added separately after scoring. No held-out score
altered the fixed candidates or release criteria.
