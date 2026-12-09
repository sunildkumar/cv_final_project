# 2026-12-09 — Bottle placement; Staged fine-tuning

PR [#76](https://github.com/sunildkumar/cv_final_project/pull/76)

## Work and tooling

Codex implemented the staged continuation, reusing the sealed Transformer
forecast and probe, existing cache and paired assessment tools. A separate
Codex reviewer owns the development and result checks. The orchestrating
Codex chat carries the held-out release decision. The planned run uses
the project W&B team and existing RTX 4090 server runtime.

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
No assessment data was opened.

## Human diagnosis and implementation

No human diagnosis or implementation is recorded for this PR so far.

## Verification and evidence

[Experiment protocol](../experiments/bottle-finetune.md).
The fit and independent review are pending.

## Remaining limitations

One seed and a release-aligned retrospective cutoff. The fixed assessment
partition has already informed previous experiments in this series.
