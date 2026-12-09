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
