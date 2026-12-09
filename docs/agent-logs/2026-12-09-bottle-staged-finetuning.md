# 2026-12-09 — Bottle placement; Staged fine-tuning

## Work and tooling

Codex implemented the staged continuation, reusing the sealed Transformer
forecast and probe, existing cache and paired assessment tools. A separate
Codex reviewer owns the development and result checks. The orchestrating
Codex chat carries the held-out release decision. The planned run uses
the project W&B team and existing RTX 4090 server runtime.

## Agent failures and corrections

No observed experiment failures at protocol freeze.

## Human diagnosis and implementation

No human diagnosis or implementation is recorded for this PR so far.

## Verification and evidence

[Experiment protocol](../experiments/bottle-finetune.md).
The fit and independent review are pending.

## Remaining limitations

One seed and a release-aligned retrospective cutoff. The fixed assessment
partition has already informed previous experiments in this series.
