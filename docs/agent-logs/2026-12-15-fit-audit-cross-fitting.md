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
