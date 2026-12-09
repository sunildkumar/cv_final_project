# Does training farther ahead improve warning timing?

Training a pooled classifier to predict failure 4.8 s ahead produced more
timely first warnings than training it 3.2 s ahead, even when judging both
within the same 3.2 s window. All three seeds improved. **The longer-horizon
models also alarmed on more successful rollouts.** This experiment does
not establish a benefit at equal test false-alarm rates.

## Design

The [protocol and validation results](raw-followups.md) motivated this
specific comparison. Before accessing held-out predictions we committed
the diagnostic at 59ccd9b and the [12-fit catalog](raw-pooled-horizons-seal.json)
at 6ad172a. Earlier project experiments used the same test collection, so
this is an exploratory held-out check. No pending model decisions changed.

Use moderate LIBERO Task 3 and the original 140 training scenes. A frozen
V-JEPA 2 encodes each disjoint 16-frame clip. Mean-pool the 2,048 tokens
and train the [25M MLP](raw-token-forecast.md) with the same optimizer,
class and episode weighting and no augmentation. Change only the forecast
horizon across 0.8, 1.6, 3.2 and 4.8 s. For seeds 2026–2028 independently
select the first epoch maximizing observed validation pre-onset AP at its
native horizon. Train and select only where the target lies within the
recorded episode. Retain post-onset training examples. The target is one
once failure has begun by the target time, and remains zero for successes.

For deployment sensitivity, score all active cutoffs, carrying terminal
outcomes forward. Freeze each threshold on the 30 validation scenes so at
most two of 44 successful episodes trigger any alert. Use the first crossing
only. A timely alert precedes the reference by more than zero and at most
3.2 s, including the upper boundary. Misses score zero. Never recalibrate
on test.

The 30 test scenes contain 44 successes and 98 provisionally timed failures.
Eight unresolved timeouts are excluded. There are 3,822 active cutoffs and
1,556 pre-onset or successful cutoffs. Common pre-onset prevalence is 25%.
Use the original annotation for hard credit. For uncertainty, retain that
time and add four blinded same-model, same-prompt draws per failure. Of
98 failures, 94 have five numeric times, two have four and two have three.
Median within-video sample SD is 0.715 s. Use a Gaussian fitted separately
per video, with point masses for zero SD, and also the empirical distribution.
At the same first alert t award F(t+3.2) − F(t). A second metric counts only
leads from 0.8 through 3.2 s inclusive. Repeated Gemini judgments can share
systematic errors. They provide no human verification.

## Results

Equal means over seeds. Native observed pre AP uses each fit's original
scoring horizon and its eligible cutoff set. Common AP and warning columns
use all active cutoffs at a fixed 3.2 s target. Warning rates divide by 98
failures and false alarms by 44 successes.

| Train s | Native observed pre AP | Common active pre AP | Hard timely | Gaussian | Empirical | Success alarm |
|---:|---:|---:|---:|---:|---:|---:|
| 0.8 | .215 | .441 | 17.3% | 13.7% | 15.2% | 7.6% |
| 1.6 | .355 | .452 | 12.2% | 10.6% | 11.2% | 7.6% |
| 3.2 | .525 | .435 | 8.8% | 8.6% | 9.1% | 10.6% |
| 4.8 | .669 | .455 | 22.1% | 24.4% | 22.2% | 12.9% |

For the 4.8 minus 3.2 comparison, hard timely counts were 23 vs 13,
23 vs 9 and 19 vs 4. Success alarm counts were 6 vs 5, 5 vs 5 and
6 vs 4 respectively. The mean of the three median signed leads among
alerted failures moved from −3.75 to −0.78 s. Even the longer-horizon
model usually warns too late. Common all-window AP of .972 versus .970
includes already-failed observations and overstates useful anticipation.

| Paired change | Mean, percentage points | Exploratory 95% interval |
|---|---:|---:|
| Hard timely | +13.3 | +2.9 to +24.6 |
| Gaussian timely | +15.8 | +9.2 to +23.1 |
| Empirical timely | +13.1 | +6.4 to +20.3 |
| Hard ≥0.8 s | +5.8 | −0.4 to +12.4 |
| Gaussian ≥0.8 s | +10.4 | +6.3 to +15.6 |
| Empirical ≥0.8 s | +7.1 | +3.8 to +11.2 |
| Successful alarms | +2.3 | 0.0 to +5.4 |
| Common pre AP × 100 | +2.0 | −0.3 to +6.1 |

Percentile intervals resample all episodes of each sampled scene together,
2,000 draws with seed 2026 shared across arms and seeds. They condition on
trained fits and thresholds, omit annotation-generation uncertainty and
have no multiple-comparison adjustment. The evidence is stronger for timing
than ranking. Unequal realized alarm rates and limited successful controls
restrict deployment claims.

The [uniform timestamp shifts](raw-test-shifts.csv) hold scores and
thresholds fixed. Moving every onset earlier or later by 0.8 s changes
native 3.2 s active mean timely counts from 8.7 to 5.3 or 14.7. At native
4.8 s the corresponding counts are 27.0, 17.0 and 42.3. These shifts
cannot represent episode-specific disagreements.

## Reproduction

[Native and common rows with training and test W&B links](raw-test-horizons.csv)
and [paired intervals](raw-test-horizon-intervals.csv) contain the exact
results. Paths are relative to `~/cv-task3-token-training/outputs` on
Bumbershoot. Use the locked training environment from the linked protocol
and the same absolute paths as the catalog. These commands describe the
original execution. Use an isolated checkout and fresh output destinations
for a replay. Never overwrite existing test artifacts.

Use 59ccd9b for staging and scoring, a leased RTX 3090 with the project's
W&B credentials, and 23d179d for analysis. The common held-out mean archive
covers 142 episodes. The independent annotation file SHA256 is
`4178c514f91a1d84ebbfc55d7bc1c41333f98d62c6570902436b1f6e3d0fbd8d`.
Its sibling five-test-plan.jsonl records the annotation release. Verify
the catalog SHA256 against
`b004325ddb2aed7529dc2333032e096b11ac3fd6821630466f23a9e1cf156329`.

```bash
export PYTHONPATH=src
py=~/cv-task3-token-training/training/.venv/bin/python
root=~/cv-task3-token-training/outputs
seal=$root/seals/pooled-horizons.json
manifest=~/cv-task3-tokens/outputs/production/manifest.jsonl
labels=~/cv-task3-moderate/outputs/annotations/labels.jsonl
five=~/cv-moderate-extra/outputs/annotations/five-test-v1.jsonl
mapfile -t fits < <("$py" -c 'import json,sys; print(*json.load(open(sys.argv[1])),sep="\n")' "$seal")
"$py" -m cv_final_project.raw_stage --test --manifest "$manifest" --labels "$labels" --output "$root/pooled-test.npz"
for fit in "${fits[@]}"; do
  "$py" -m cv_final_project.raw_train test --catalog "$seal" --arm pooled \
    --manifest "$manifest" --labels "$labels" --output "$(dirname "$fit")" \
    --device gpu --workers 1 --wandb online --pooled-cache "$root/pooled-test.npz"
done
# Switch the reporting checkout to 23d179d.
"$py" -m cv_final_project.raw_horizons "$five" /tmp/test-horizons.csv --test-catalog "$seal" "${fits[@]}"
"$py" -m cv_final_project.raw_horizon_intervals "$five" /tmp/test-horizon-intervals.csv --test-catalog "$seal" "${fits[@]}"
"$py" -m cv_final_project.raw_sensitivity "$seal" /tmp/test-shifts.csv
```
