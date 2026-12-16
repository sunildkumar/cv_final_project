# 2026-12-15 — Fit audit; Cross-fitting

## Work and tooling

Codex integrated the experiment, controlled admission, inspected evidence and
reported results. Sol agents tune_models, tune_data and tune_loop implemented
models, split and normalized loading, and training metrics with CPU fixtures.

## Agent failures and corrections

Prior guided runs lacked per-epoch validation KL. Prior checkpoint selection
and scoring shared validation scenes. This study isolates model selection on
100 training scenes and monitors both stages. A private writable uv cache
resolved sandbox access in focused tests.

## Human diagnosis and implementation

Sunil challenged whether fits were adequate and requested capacity changes.

## Verification and evidence

[Protocol and results](../experiments/bottle-fit-audit.md). 19 focused CPU
tests passed including scene folds, width and depth and miniature fits.

## Remaining limitations

The 30 development scenes have previously influenced the research direction.

All six one-epoch qualifications and full runs exited successfully. The full
CPU suite passed 593 tests with nine skips. Recomputed four classification
metrics from saved probabilities and verified identical row, scene and
target arrays across methods and seeds. An early summary attempt correctly
stopped on a missing completion file. After all runs finished, it passed.
Visual inspection caught missing MSE tick labels in the first plot and
the reporting script now enables those labels. Epoch 20 overstated the
guidance penalty. The report separates that observation from selected fits.
