# Forecasting persistent failure state

## Protocol frozen before fitting

Use the [moderate and original monitor inputs](moderate-monitor.md), including
their immutable provisional Gemini labels and scene splits. No human-reviewed
times are assumed. The same test sets have already informed earlier research.
This is a paired exploratory follow-up, with no new held-out collection.

For each active complete 16-frame observation ending at frame f, predict
whether breakdown has occurred by f+h. Use 20 Hz timestamps, an inclusive
onset and persistent positive state. Success trajectories are always negative.
Keep observations after onset. Exclude unresolved timeouts, terminal inputs
and targets beyond the recorded final frame. A target exactly at the terminal
frame is eligible. This can preferentially remove successes as H grows.
The primary metric is pooled AP on this observed support.

Fit all ten configurations separately at 3.2 s first, then 0, 0.8, 1.6,
2.4 and 4.8 s. Skip four redundant zero-offset residual variants at zero.
This yields 56 fits per cohort. Each auxiliary model predicts exactly the
single future V-JEPA embedding h/16 clips ahead using an additive residual.
Only complete available targets contribute MSE. At zero, the prior multi-step
auxiliary objective would answer a different question. Use the previous
Lightning settings, seed 2026, equal class and within-class trajectory loss
mass, unit auxiliary weight, 100 epochs maximum, patience 12. Freeze all
selections per cohort and horizon before its held-out scoring. First maximum
validation AP selects each checkpoint. Use the highest validation AP for any
headline model. Choose each alert threshold on validation to allow at most
5% of successful trajectories to alarm. Keep the training-only elapsed clock.

Pre-onset AP retains successes and observations strictly before breakdown.
At H=0 this subset has no positives and AP is undefined. First-alert lead is
raw onset minus observed time. Count leads above H as too early, (0,H] as
timely, nonpositive as at/after onset, and absent as missed. H=0 has no
positive warning interval. Use active_predictions.csv for sensitivity only,
carrying terminal state forward while preserving scores and thresholds.
The clock falls back to 0.5 at unsupported training times. Also compare on
the intersection of observed support across all horizons and stratify recall
by actual lead. Adjacent windows and attempts from one scene are dependent.

## Reproduction

Training and scoring use a19cc6c. The frozen protocol commit c92cee4 was
followed by a CSV precision correction before launch. Run on the shared
Bumbershoot filesystem from the checkout at `~/cv-task3-horizons`. Use a
fresh output root when repeating. Assign a leased GPU via CUDA_VISIBLE_DEVICES
for fitting. The original run sharded each matrix with --only, sharing one
plan.json per group. Test scoring is CPU. W&B uses cv-final-project and
libero-forecasting. Install uv and configure the project credentials first.

```bash
set -euo pipefail
uv sync --project training --locked --extra cu128
export OMP_NUM_THREADS=2
run() { uv run --project training --no-sync --env-file "$HOME/cv_final_project/.env" python "$@"; }
c=~/cv-task3-moderate-cache/outputs
for frames in 64 0 16 32 48 96; do
  seconds=$(python3 -c "print($frames/20)")
  for cohort in original moderate; do
    out=outputs/$cohort/h$frames
    cache=$c/production
    labels=~/cv-task3-moderate/outputs/annotations/labels.jsonl
    extra=()
    if [[ $cohort == original ]]; then
      cache=~/cv-task3-cache/outputs/production
      labels=~/cv-task3-pilot/outputs/gemini326/labels.jsonl
      extra=(--reset-manifest "$c/original/reset/manifest.jsonl")
    fi
    matrix=(--target monitor --reset include --horizon "$seconds" --cache "$cache" --labels "$labels" --output "$out" "${extra[@]}")
    audit=("$out" "$cache/vjepa/manifest.jsonl" "$labels")
    run scripts/task3_matrix.py fit --device gpu "${matrix[@]}"
    run scripts/task3_monitor_audit.py "${audit[@]}" --freeze-selections
    run scripts/task3_matrix.py test --device cpu "${matrix[@]}"
    run scripts/task3_monitor_audit.py "${audit[@]}"
  done
done
```

From the reporting revision run
`python3 scripts/task3_horizon_report.py ~/cv-task3-horizons/outputs horizons.csv`.
The CSV links each fit and test W&B run. Epoch numbers start at one.
Auxiliary skill is one minus prediction MSE divided by persistence MSE.

For post-test auditing, use the corrected script from cd6dfad or later
in a second checkout while keeping training and matrix scoring at a19cc6c.
The initial post-test console output requested a legacy coverage field
and stopped. The correction only changes the printed summary.

## Reading the results

A 3.2 s forecast predicts state at a deadline. A positive example may
already have failed or may fail just before that deadline. Neither pooled
AP nor a timely first alert establishes 3.2 seconds of warning. Use
[the independent lead and censoring analysis](https://github.com/sunildkumar/cv_final_project/pull/58)
for actual lead distributions and
[the horizon curves](https://github.com/sunildkumar/cv_final_project/pull/59)
for architecture comparisons. These models operate causally on cached clips
from decoded videos. The source videos can use inter-frame compression
across observation boundaries. Equivalence to raw live camera input has
not been established. No effect size from compression has been measured.

## Priority result at 3.2 seconds

The [per-run table](task3-horizon-results.csv) records every operating point,
checkpoint epoch, AP, balanced accuracy, alert counts, auxiliary error and
W&B link. The validation winners use the residual objective. On the original
collection, RNN validation AP was 0.9623. On moderate, GRU validation AP was
0.9860. Test comparisons keep those choices fixed.

| Collection | Model | Pooled AP | Pre-onset AP | Timely first alerts | Success alarms |
|---|---|---:|---:|---:|---:|
| Original | Clock | .877 | .190 | 4/46 | 4/100 |
| Original | Latest DINO | .953 | .390 | 8/46 | 2/100 |
| Original | RNN + auxiliary | .966 | .483 | 17/46 | 3/100 |
| Moderate | Clock | .948 | .362 | 0/98 | 3/44 |
| Moderate | Latest DINO | .969 | .490 | 16/98 | 6/44 |
| Moderate | GRU + auxiliary | .970 | .530 | 46/98 | 7/44 |

Original pooled AP covers 2,336 windows, with 1,056 positives. Removing
already-failed observations leaves 178 positives among 1,458 windows.
Moderate goes from 2,263/3,257 to 389/1,383. The shift in prevalence alone
can change AP. Compare models within each column and collection.

Of 46 original failures the selected RNN alerted too early on six, at or
after onset on 22, and missed one. Of 98 moderate failures the GRU alerted
too early on 14 and at or after onset on 38. Its test false-alarm rate of
15.9% exceeds the validation target substantially. The selected models show
anticipatory ranking signal, with limited timely coverage and imperfect
threshold transfer. This does not establish an auxiliary-loss advantage.

### Numerical checks

Use audit revision f60afe3 or later for all groups when reproducing. The
reset model broadcasts one logit, but vectorized float32 sigmoid can round
the final packed lane differently. The moderate 0.8 s validation audit
stopped on a 5.96e-8 discrepancy. The corrected audit requires agreement
within float32 epsilon and identical decisions. Published primary metrics
use the original exported probabilities. Replaying all active cutoffs can
also change sigmoid rounding. Sensitivity comparisons reuse the primary
scores wherever the same observation appears.

## Full sweep

Each row uses the highest pooled validation AP within its collection and
horizon. Suffix 1 means auxiliary prediction. Pre-onset prevalence and AP
include successes. Timely counts require strictly positive lead no greater
than H. At zero there is no such interval. Alarm counts use observed support.
The original denominators are 46 failures and 100 successes. Moderate has
98 failures and 44 successes.

| Cohort | H (s) | Selected | Test AP | Pre-onset prevalence | Pre-onset AP | Clock pre-onset AP | Timely | Success alarms |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| original | 0.0 | vjepa-gru-0 | 0.979 | 0.000 | — | — | — | 4 |
| original | 0.8 | vjepa-gru-0 | 0.976 | 0.026 | 0.188 | 0.044 | 11 | 3 |
| original | 1.6 | vjepa-transformer-1 | 0.971 | 0.054 | 0.344 | 0.090 | 16 | 5 |
| original | 2.4 | vjepa-rnn-1 | 0.970 | 0.086 | 0.457 | 0.138 | 16 | 3 |
| original | 3.2 | vjepa-rnn-1 | 0.966 | 0.122 | 0.483 | 0.190 | 17 | 3 |
| original | 4.8 | vjepa-transformer-1 | 0.953 | 0.204 | 0.557 | 0.303 | 24 | 4 |
| moderate | 0.0 | vjepa-gru-0 | 0.984 | 0.000 | — | — | — | 4 |
| moderate | 0.8 | vjepa-gru-1 | 0.983 | 0.065 | 0.199 | 0.097 | 1 | 4 |
| moderate | 1.6 | vjepa-gru-0 | 0.982 | 0.133 | 0.375 | 0.188 | 18 | 3 |
| moderate | 2.4 | vjepa-gru-1 | 0.978 | 0.205 | 0.462 | 0.277 | 37 | 8 |
| moderate | 3.2 | vjepa-gru-1 | 0.970 | 0.281 | 0.530 | 0.362 | 46 | 7 |
| moderate | 4.8 | vjepa-gru-1 | 0.971 | 0.439 | 0.666 | 0.516 | 65 | 7 |

At every positive horizon the validation winner ranks pre-onset windows
better than the clock on both collections. Increasing H widens the positive
interval and changes which observations survive censoring. Higher AP at
longer horizons therefore does not demonstrate better long-range skill.
For example, moderate pre-onset prevalence rises from 6.5% to 43.9%.
The single-seed comparisons cannot resolve small architecture differences.
The zero-horizon rerun selected the plain GRU in both cases. Moderate AP
matched the previous 0.9844. Original AP was 0.9791 versus 0.9798 previously
on a different GPU. The same seed did not reproduce identical results.

For deployment the observed-only alarm counts are optimistic. Following
each still-active episode until termination at the unchanged 3.2 s thresholds
gives 13/100 original and 19/44 moderate successful episodes with alarms.
The primary evaluation drops late inputs when the prediction target falls
past the recording. A live monitor cannot know that exclusion in advance.

### What warning time was actually achieved?

The independent audit compared the same 3.2 s validation winners on three
sets of inputs. Fixed support keeps only observations with 4.8 s of recorded
follow-up. Active support carries terminal state forward. Neither sensitivity
refits a model or recalibrates a threshold.

| Cohort | Pre-onset AP observed / fixed / active | Success alarms observed / fixed / active |
|---|---:|---:|
| Original | .483 / .517 / .373 | 3 / 3 / 13 of 100 |
| Moderate | .530 / .556 / .447 | 7 / 6 / 19 of 44 |

Among positive pre-onset windows, threshold recall falls with actual lead.
Bins exclude their lower endpoint and include their upper endpoint.

| Cohort | 0–0.8 s | 0.8–1.6 s | 1.6–2.4 s | 2.4–3.2 s |
|---|---:|---:|---:|---:|
| Original | 23/45 | 14/45 | 10/44 | 8/44 |
| Moderate | 60/98 | 36/97 | 28/97 | 24/97 |

At the episode level, requiring at least 1.6 s of lead while staying within
the 3.2 s interval leaves 4/46 original and 14/98 moderate first alerts.
A useful warning signal exists, but a dependable multi-second alarm remains
an open problem. Across the sweep, sensitivity replay changed no threshold
decisions. Maximum absolute score drift was 2.39e-6. Using the first static
score throughout changed pooled AP by at most 0.00147 through altered ties.
