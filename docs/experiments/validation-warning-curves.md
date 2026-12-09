# First-warning tradeoffs on moderate validation

How often does the first warning fall within 3.2 seconds before breakdown
as we tolerate more false alarms? At a 10% budget the raw-token head
warned in time on 34 of 101 failed rollouts. The auxiliary head warned on
25 and the pooled head on 14. Each alarmed on 4 of 44 successes.

Each cell gives single-timestamp / five-label Gaussian credit in percent.
All three heads use the original 140 training scenes, seed 2026 and the
first peak validation pre-onset AP checkpoint from a196afe. These are
descriptive validation results on 30 scenes. No test data or refits.

| Budget | Actual false alarms | Pooled | Raw | Raw + auxiliary |
|---|---:|---:|---:|---:|
| 5% | 2/44 | 11.9 / 10.9 | 16.8 / 12.4 | 17.8 / 11.7 |
| 10% | 4/44 | 13.9 / 12.5 | 33.7 / 26.4 | 24.8 / 17.4 |
| 20% | 8/44 | 23.8 / 22.8 | 43.6 / 36.8 | 32.7 / 25.1 |
| 30% | 13/44 | 37.6 / 34.9 | 48.5 / 41.1 | 35.6 / 31.4 |

For each head, sort successful rollout maxima over every active clip
descending. Set the threshold just above the zero-indexed maximum at
floor(44 × budget), using float64 nextafter and inclusive crossing.
Sweep one threshold per permitted count, with zero for the unrestricted
endpoint. Ties can leave budget unused. These connected operating points
are a calibration policy, not an optimized envelope. Credit need not
increase because the first crossing may become too early.

For first crossing t, hard credit is one when t < onset ≤ t + 3.2.
The Gaussian sensitivity assigns probability mass over that interval
using the mean and sample SD of numeric repeat labels. Identical labels
give a point mass. Missing alarms get zero under both rules. The denominator
is all 101 resolved failures. The repeat annotations are correlated model
judgments, not independent human ground truth. Histograms use original
timestamps and show absent alarms separately. Additional CSV columns
require at least 0.8 seconds of lead.

## Reproduction

Run on Bumbershoot with the existing selected exports and annotation files.

```sh
uv run --project training --locked --extra cpu --with matplotlib==3.11.2 python -m cv_final_project.warning_curves \
 ~/cv-task3-token-training/outputs/production \
 ~/cv-task3-tokens/outputs/production/manifest.jsonl \
 ~/cv-task3-moderate/outputs/annotations/labels.jsonl \
 ~/cv-moderate-extra/outputs/annotations/five-val-v1.jsonl \
 ~/cv-task3-token-training/outputs/diagnostics/warnings
```

The output directory contains the sweep, operating-point counts, episode
leads and PNG/PDF figures. See [training results](raw-token-forecast.md)
and [five-label reference](raw-validation-soft.csv). No new W&B runs.

## Training-horizon figures

The companion renderer consumes the native and common-window validation
tables and paired intervals produced by the training campaign. It displays
available seed counts so partial exports remain interpretable. Native
scores vary with the target prevalence and the amount of warning time
that counts as timely. Use the fixed 3.2-second row for a common question.
With the tables exported by the campaign, run

```sh
uv run --locked --with matplotlib==3.11.2 python scripts/plot_warning_horizons.py /tmp/validation-horizons.csv outputs/warnings --intervals /tmp/horizon-intervals.csv
```

## Independent sealed pooled test audit

Only the 12 pooled horizon checkpoints were released for this analysis.
The SHA256 of `seals/pooled-horizons.json` is
`b004325ddb2aed7529dc2333032e096b11ac3fd6821630466f23a9e1cf156329`.
The test contains 98 resolved failures and 44 successes. At a common
3.2-second scoring horizon, training at 4.8 rather than 3.2 seconds
increased timely warnings from 8.8% to 22.1% averaged over seeds
2026–2028. The change was +13.3 percentage points (paired 95% scene
interval +2.9 to +24.6). Gaussian credit rose from 8.6% to 24.4%.
Pre-onset AP changed by +2.0 points (−0.3 to +6.1). Successful-rollout
alarms also increased from 10.6% to 12.9%. The validation-calibrated
5% budget did not transfer to test. This comparison does not establish
an effect at matched test false-alarm rates.

At revision 59ccd9b, on a leased RTX 3090 with the locked cu128
environment, the following commands reproduce scoring in a fresh output
copy with the catalog's original absolute paths. Existing output
directories are protected. Use the training campaign's report worker
to create the two test CSVs, then run the independent audit from this PR.
W&B URLs are in the campaign tables and per-run `pooled-test/wandb.json`.

```sh
root=~/cv-task3-token-training/outputs
manifest=~/cv-task3-tokens/outputs/production/manifest.jsonl
labels=~/cv-task3-moderate/outputs/annotations/labels.jsonl
five=~/cv-moderate-extra/outputs/annotations/five-test-v1.jsonl
seal=$root/seals/pooled-horizons.json
export WANDB_ENTITY=cv-final-project OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
uv run --project training --locked --no-sync python -m cv_final_project.raw_stage --manifest "$manifest" --labels "$labels" --test --output "$root/pooled-test.npz"
uv run --no-project python -c 'import json,sys;print(*json.load(open(sys.argv[1])),sep=chr(10))' "$seal" > /tmp/pooled-list
while read -r fit; do
  uv run --project training --locked --no-sync --env-file ~/cv_final_project/.env python -m cv_final_project.raw_train test --catalog "$seal" --manifest "$manifest" --labels "$labels" --arm pooled --output "$(dirname "$fit")" --device gpu --wandb online --workers 1 --pooled-cache "$root/pooled-test.npz" </dev/null
done < /tmp/pooled-list
uv run --no-project python scripts/audit_pooled_holdout.py "$root" "$manifest" "$labels" "$five" /tmp/test-horizons.csv /tmp/test-horizon-intervals.csv
uv run --locked --with matplotlib==3.11.2 python scripts/plot_warning_horizons.py /tmp/test-horizons.csv "$root/diagnostics/warnings/test" --intervals /tmp/test-horizon-intervals.csv --split test
```

For a single slide comparing timely and false alarms at the common
3.2-second scoring horizon, run
`uv run --locked --with matplotlib==3.11.2 python scripts/plot_pooled_alarm_tradeoff.py /tmp/test-horizons.csv outputs/warnings/test`.
The chart shows each seed and its group mean. Thresholds remain frozen
from validation.

## Sealed scene-count comparison

The separate scaling release uses the same 98 timed failures and 44
successes. For pooled heads trained and scored at 3.2 seconds, the mean
of seeds 2026–2028 changed as follows. AP uses all active clips or its
pre-onset subset. Each run retains its own fixed validation threshold.

| Train scenes | Timely | Successful alarms | All AP | Pre-onset AP |
|---:|---:|---:|---:|---:|
| 140 | 8.8% | 10.6% | .9695 | .4353 |
| 190 | 17.3% | 10.6% | .9760 | .4738 |
| 280 | 20.1% | 9.8% | .9769 | .4883 |

Doubling scenes improved timely warnings by 11.22 percentage points
(paired 95% scene interval 5.90 to 17.32). Requiring at least 0.8 seconds
of lead reduced the difference to 2.72 points (0.00 to 5.80). More data
helped near onset, with weaker evidence for additional reaction time.
Actual successful-rollout alarms changed by −0.76 points (−3.47 to 1.71).
These intervals condition on the three seeds and thresholds.

The seven new pooled checks include six scaling fits and one narrow
control. Scoring used revision 76124bf, the RTX 3090 and
`seals/scaling-narrow.json`, whose SHA256 is
`0d406a734ce444cff184802b377c49b4f1a43b4f0dbcb8053ec409e99829c4eb`.
Use the previous test commands with this catalog and restrict the loop
to pooled entries. For each expansion n in 50 and 140, use the archived
`~/cv-moderate-extra/outputs/merged-$n/{tokens,labels}.jsonl` and stage
`$root/pooled-test-$n.npz`. Both restaged archives matched the base
means. Narrow uses the original paths. Run links and the selection
protocol are in the training campaign tables.

```sh
uv run --no-project python scripts/audit_scaling_holdout.py "$root" "$manifest" "$labels" "$five" /tmp/test-scaled-pooled.csv
uv run --locked python scripts/audit_scaling_intervals.py "$root" "$manifest" "$labels" "$five" /tmp/test-pooled-intervals.csv
uv run --locked --with matplotlib==3.11.2 python scripts/plot_pooled_alarm_tradeoff.py /tmp/test-horizons.csv outputs/warnings/test --scaling /tmp/test-scaled-pooled.csv
```

The eighth catalog entry used the +50 manifest and labels with arm raw,
two workers, an RTX 4090 and no pooled cache. To include it in the audit,
replace the first CSV path above with `/tmp/test-scaling.csv --include-raw`.

## Fit diagnostics and presentation trends

Use `scripts/campaign_fit_curves.py ROOT OUTPUT` with matplotlib to compare
all 33 fits. ROOT is the shared token-training outputs directory above.
The selected CSV includes the first peak validation pre-onset AP, train
and validation AP/BCE at that epoch and the final epoch, W&B links and
completion flags. The PDF groups histories by input, scene count,
horizon and capacity. Use `--provisional` while any fit is active.
Run the same command in the authenticated training environment with
`--verify-wandb` to compare every completed epoch's eight AP/BCE values
against W&B. Live fits remain outside this check until they finish.

For paired seed lines, use matplotlib and run
`python scripts/plot_campaign_trends.py /tmp/test-horizons.csv /tmp/test-scaled-pooled.csv OUTPUT/selected.csv OUTPUT/trends`.
The scene and horizon charts use the sealed test rows. The scaling axis counts eligible training trajectories (667, 910 and
1,346). The auxiliary chart is descriptive validation evidence. Weights
zero and one use only matched, completed RTX 4090 seeds. The separate
RTX 3090 weight-zero control is retained in the full fit diagnostics.
Weights 10 and 100 each use one RTX 3090 fit when complete. Dropout random-state histories differed across
GPU families. These means cannot isolate a hardware-independent dose response.

### Additional authorized checks

For the short token pair and shallow control, use the same 76124bf
scoring command on RTX 4090, two workers, original manifest and labels,
the arm named by each catalog path and no pooled archive. Reconstruct
the native and common exports with the same holdout audit command,
replacing the CSV and adding these explicit release arguments.

| CSV | Catalog | SHA256 |
|---|---|---|
| /tmp/test-short-pair.csv | short-pair | 2e4c07740d6b020d87ab1e9380fcd61ad485821253c05e92da021176899f50da |
| /tmp/test-shallow.csv | shallow | dc4bf90946314e6eee4ca5a9953891a338a6b52540ac15994ab0e4c1934eba1a |

Pass the catalog name with `--catalog` and its digest with `--sha256`.
All three exports matched independent reconstruction. For the short
pair trained at 1.6 seconds and scored at 3.2 seconds, auxiliary minus
raw pre-onset AP was −0.0097 (paired interval −0.0396 to +0.0117).
Timely credit increased by 8.16 percentage points (0 to 16.16).
These are single-seed test comparisons at fixed validation thresholds.
