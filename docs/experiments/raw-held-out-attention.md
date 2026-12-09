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
Its matched comparison waits for release of the original raw family.

[Short rows and W&B](raw-test-short-pair.csv) · [Shallow row and W&B](raw-test-shallow.csv)
· [Paired intervals](raw-test-short-intervals.csv) · [Short onset shifts](raw-test-short-pair-shifts.csv)
· [Shallow onset shifts](raw-test-shallow-shifts.csv)

## Reproduction

Use Bash and the locked training environment. The linked follow-up report
gives fit commands and selection revisions. All three tests ran at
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
