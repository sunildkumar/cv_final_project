# Does doubling the number of training scenes improve warnings?

On the same moderate LIBERO Task 3 test episodes, doubling training scenes
raised active pre-onset average precision by **5.3 points** and the fraction
of failures warned about in time by **11.2 points**. Successful-rollout
false alarms were similar across sizes. Most failures still lacked advance
warning, especially at least 0.8 s ahead.

## Protocol

The [registry](../../src/cv_final_project/raw_campaign.py) locked the
nested comparison before the first held-out release. The [second catalog](raw-scaling-narrow-seal.json)
fixed six additional pooled fits, a narrow control and a separate raw-token
fit. The main comparison below uses the pooled head. These comparisons reuse a project
test collection seen in earlier work and remain exploratory.

Use the same [training and selection procedure](raw-followups.md) across
140, 190 and 280 training scenes, five attempts per scene. Keep the original
30 validation and 30 test scenes. Mean-pool frozen V-JEPA 2 tokens and fit
the 25.15M MLP on each nested set for seeds 2026–2028. No augmentation.
Select by observed validation pre-onset AP, forecasting 3.2 s ahead.
More scenes also mean more optimizer updates per epoch. Missing annotations
can change the training mix. This study isolates neither effect.

Apply the [same warning rules and five-label diagnostic](raw-held-out-horizons.md).
On 3,822 active windows carry terminal outcomes forward. The 1,556 pre-onset
or successful cutoffs have 25% positives. Keep the active threshold from
validation for each fit. The first alert earns hard credit if it precedes
the original onset by at most 3.2 s. Misses earn zero. Gaussian and empirical
credit average over provisional repeated Gemini judgments. Exclude eight
unresolved timeouts. No threshold adjustment uses test outcomes.

## Three-seed held-out means

| Training scenes | Observed pre AP | Active pre AP | Timely / 98 | ≥0.8 s / 98 | Gaussian | Empirical | Success alarm / 44 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 140 | .525 | .435 | 8.7 | 5.0 | .086 | .091 | 4.7 |
| 190 | .552 | .474 | 17.0 | 9.0 | .170 | .175 | 4.7 |
| 280 | .562 | .488 | 19.7 | 7.7 | .162 | .176 | 4.3 |

All three 280-scene fits improved hard timely counts over their 140-scene
counterparts (21 vs 13, 17 vs 9, 21 vs 4). Gains beyond the intermediate
size are less consistent. Actual successful-rollout alarm rates were about
10%, exceeding the 5% validation calibration target.

Resample all 30 scenes together across seeds and arms (2,000 draws, seed
2026). Conditional 95% percentile intervals below compare 280 minus 140 in
percentage points. They omit retraining, threshold estimation and prompt
uncertainty. No multiple-comparison adjustment was applied.

| Metric | Change | Interval |
|---|---:|---:|
| Active pre AP × 100 | +5.3 | +3.0 to +8.4 |
| Hard timely | +11.2 | +5.9 to +17.3 |
| Hard ≥0.8 s | +2.7 | 0.0 to +5.8 |
| Gaussian timely | +7.6 | +4.5 to +10.9 |
| Empirical timely | +8.5 | +4.6 to +12.7 |
| Successful alarms | −0.8 | −3.5 to +1.7 |

### Smaller head control

With the original 140 scenes and seed 2026, reducing both hidden widths
from 4,528 to 512 reduced parameters from 25,153,041 to 787,969. Validation
observed pre AP fell from .678 to .664 and active pre AP moved from .572
to .575. Test active pre AP fell from .454 to .441 (difference −.013,
interval −.033 to +.005). Both alarmed on five successes. The narrow model
warned in time on 15 failures versus 13. This single seed gives little
evidence that the larger pooled head was necessary.

## Evidence and reproduction

* [Original scores and W&B](raw-test-horizons.csv)
* [Expanded and narrow scores and W&B](raw-test-scaled-pooled.csv)
* [Paired held-out intervals](raw-test-pooled-intervals.csv)
* [Validation diagnostics](raw-validation-table.csv) and [paired validation intervals](raw-validation-family-intervals.csv)

Paths are relative to `~/cv-task3-token-training/outputs` on Bumbershoot.
Use the nested fit commands in the linked protocol. The narrow run used
bcca281 on RTX 3090 with the original pooled command plus `--hidden 512
--tag narrow --workers 1` and output `followups/narrow/pooled`. The same
GPU type scored tests. The execution agent independently reconstructed
all seven new pooled rows. The expanded manifests give the same test
features. Separate archive metadata binds each archive to its own manifest.

Use the locked training environment and Bash variables in the original
held-out report. That report's `seal` stays bound to the original 12.
Execute staging and scoring at 76124bf and analysis at b4a56d9. Use
isolated replay destinations to preserve original artifacts. Verify the
second seal SHA256
`0d406a734ce444cff184802b377c49b4f1a43b4f0dbcb8053ec409e99829c4eb`.

```bash
second=$root/seals/scaling-narrow.json
for n in 50 140; do
  src=~/cv-moderate-extra/outputs/merged-$n
  "$py" -m cv_final_project.raw_stage --manifest "$src/tokens.jsonl" \
    --labels "$src/labels.jsonl" --test --output "$root/pooled-test-$n.npz"
done
mapfile -t dirs < <("$py" -c 'import json,sys; print(*[p for p in json.load(open(sys.argv[1])) if p.endswith("/pooled")],sep="\n")' "$second")
for fit in "${dirs[@]}"; do
  m=$manifest; l=$labels; archive=$root/pooled-test.npz
  for n in 50 140; do
    if [[ $fit == */extra$n* ]]; then
      src=~/cv-moderate-extra/outputs/merged-$n
      m=$src/tokens.jsonl; l=$src/labels.jsonl; archive=$root/pooled-test-$n.npz
    fi
  done
  "$py" -m cv_final_project.raw_train test --catalog "$second" --arm pooled \
    --manifest "$m" --labels "$l" --output "$(dirname "$fit")" \
    --device gpu --workers 1 --wandb online --pooled-cache "$archive"
done
# Switch the reporting checkout to b4a56d9.
"$py" -m cv_final_project.raw_horizons "$five" /tmp/test-scaled-pooled.csv --test-catalog "$second" "${dirs[@]}"
"$py" -m cv_final_project.raw_family_intervals "$root" "$five" /tmp/test-pooled-intervals.csv --catalog "$seal" "$second"
```

## Separate raw-token fit on 190 scenes

The eighth released fit used the [two-block raw attention model](raw-token-forecast.md)
on RTX 4090 with seed 2026. Its paired original raw comparator belongs to
the [primary three-seed family](raw-held-out-attention.md), reported separately. On the unchanged
test cohort, observed pre AP was .544 and active pre AP .490. The first
alert was timely on 17 of 98 failures, at least 0.8 s ahead on 11. Two
of 44 successful rollouts triggered alarms. Gaussian and empirical credit
were .179 and .184. This single arm cannot establish a raw scaling effect.

The execution agent verified all eight rows and all 72 pooled interval rows.
See [all second-release rows and W&B](raw-test-scaling.csv) and
[uniform onset shifts](raw-test-scaling-shifts.csv). Use the same environment
and shell variables above. Execute tests at 76124bf and analysis at b4a56d9.

```bash
src=~/cv-moderate-extra/outputs/merged-50
"$py" -m cv_final_project.raw_train test --catalog "$second" --arm raw \
  --manifest "$src/tokens.jsonl" --labels "$src/labels.jsonl" \
  --output "$root/followups/extra50" --device gpu --workers 2 --wandb online
# Switch the reporting checkout to b4a56d9.
"$py" -m cv_final_project.raw_horizons "$five" /tmp/test-scaling.csv \
  --test-catalog "$second" "${dirs[@]}" "$root/followups/extra50/raw"
"$py" -m cv_final_project.raw_sensitivity "$second" /tmp/test-scaling-shifts.csv
```
