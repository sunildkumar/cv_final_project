# 2026-12-09 — Bottle placement; Staged fine-tuning

PR [#76](https://github.com/sunildkumar/cv_final_project/pull/76)

## Work and tooling

Codex implemented the staged continuation, reusing the sealed Transformer
forecast and probe, existing cache and paired assessment tools. A separate
Codex reviewer checked the selection seal and the scoring artifacts. The
orchestrating Codex chat cleared the assessment after independent review.
The fits used the project W&B team and verified RTX 4090 device leases.

## Agent failures and corrections

The two initial development stages at source `9c203a2` exited before
optimization. Their per-lead minibatch replays missed the frozen-probe
logit tolerance by producing maximum deviations of 0.002681 and 0.002482.
Codex and the independent reviewer traced the parity comparison to the
batching difference. The retry restores the original episode-major BF16
inference batches for parity, records the per-lead alternative as a
diagnostic, and keeps the original training and selection settings.
The first receipts and terminal logs remain in
`/millcreek/home/sunil/cv-bottle-finetune/outputs/development-9c523.GXE3pl`.
No assessment data was opened during the failed runs. The first plot
also truncated the negative exponent in the backbone learning rate
legend. Codex fixed the filename parsing and regenerated the figures.

## Human diagnosis and implementation

No human diagnosis or implementation is recorded for this PR so far.

## Verification and evidence

[Experiment protocol, results and W&B links](../experiments/bottle-finetune.md).

- `make test PYTEST_ARGS="-q"` passed 175 tests and skipped 23. The
  locked training runtime passed eight targeted CPU tests with CUDA
  hidden, including exact probe/scaler replay, a delayed gradient from
  the initially zero head, and rejection before loading a cache on
  seal mismatch.
- Both exact-layout GPU fits exited successfully. The independent
  reviewer recomputed all ten stopping decisions from saved validation
  logits, checked exact scaler values, and validated the fixed five-lead
  selection before the assessment cache was accessed.
- The assessment job exited successfully. Its independent audit verified
  300 clip fingerprints, all metric rows, and all 2,000 paired scene
  draws. The report includes receipt and raw-array hashes.
- Core, encoder and hub CPU CI and GitGuardian passed for the fit source.
  Both final plots were inspected with matching local and server hashes.

## Remaining limitations

One seed and a release-aligned retrospective cutoff. The fixed assessment
partition has already informed previous experiments in this series.
