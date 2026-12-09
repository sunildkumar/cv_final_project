# Does retaining patch tokens help 3.2-second breakdown forecasts?

## First-round plan before fitting

Use moderate Task 3 only, with the frozen scene split and provisional
Gemini onset annotations from the [forecast sweep](task3-horizons.md).
The pooled control receives the average of exactly the tokens used by
the raw model. Compare its capacity-matched classifier with a learned
CLS readout over raw tokens. The third arm adds residual prediction of
the token grid four clips ahead to the raw classifier. Only that auxiliary
target may use future video during training. All inference inputs end at
the observation cutoff.

Hold seed 2026, effective batch size 64 (eight accumulated microbatches
of eight), maximum 40 epochs and patience 8 fixed. Choose the first maximum
strictly pre-onset validation AP separately per arm, including successful
episodes as negatives. Overall AP is a secondary diagnostic. Repeated validation inspection and earlier use of
these scenes make these exploratory comparisons. Hold test scoring until
validation diagnostics are reviewed. No hyperparameter search in round one.

First run a separate train-only memorization check on 64 examples for
30 epochs per arm. Its purpose is to catch inability to fit a tiny sample.
It provides no estimate of generalization. Any necessary memory adjustment
must be documented and applied consistently before production fitting.

Primary contrasts are raw minus pooled and auxiliary minus raw. Bootstrap
validation scenes jointly across arms with replacement 2,000 times using
seed 2026. Recompute AP with all clips from every sampled scene. Report
percentile ranges conditional on selected checkpoints. These intervals
omit training-seed and checkpoint-selection variability.

## Interpretation rules

- Inspect train and validation in evaluation mode with the same checkpoint
  and metrics. Compare classification BCE separately from the auxiliary
  term. Report both pooled and pre-onset ranking because overall scores
  can reward recognition after a breakdown has already happened.
- Sustained improvement on train alongside worsening validation loss or
  ranking supports overfitting. A single noisy AP maximum is weak evidence.
  BCE can worsen from miscalibration even when ranking holds steady.
- Poor tiny-set fit motivates checking optimization and wiring first.
  Small train/validation gaps alone cannot distinguish underfitting,
  annotation ambiguity and limits of the available visual evidence.
- Compare token prediction error against copying the current token grid.
  Inspect the weighted auxiliary gradient norm relative to classification
  and their cosine on shared parameters. Better token prediction need
  not improve classification.
- Additional independent scenes are most plausible when train performance
  substantially exceeds validation and the effect is consistent across
  metrics. Only a controlled learning curve directly measures the benefit.
