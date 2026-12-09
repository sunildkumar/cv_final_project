# 2026-12-08 — Matched monitor

## Work and tooling

The training agent owns fitting and the selection gate. Codex implemented
a separate CPU analysis of exported test scores. The analysis reconstructs
active labels and compares models within the same scene and cutoff.

## Agent failures and corrections

The original monitor results were already known. A local wiring
fixture temporarily pointed the reset input at existing latest-image scores
to exercise file parsing before reset scores existed. Its outputs are
excluded from evidence. The final check requires constant reset scores per scene.

## Human diagnosis and implementation

No human review of these calculations is recorded.

## Verification and evidence

Two CPU fixtures passed, covering tied AP, pair ties, excluded unmatched
groups and scene weighting. Production checks pending.

[PR #56](https://github.com/sunildkumar/cv_final_project/pull/56) adds
paired differences against the latest-image baseline after inspecting the
original point estimates. Three CPU tests passed. All original held-out
masks and matched AP summaries agreed. The rendered figure was inspected.
These are exploratory comparisons. See the [report](../experiments/matched-monitor.md).

All moderate labels, window identities and matched AP summaries agreed
with the training exports. The added same-encoder contrasts and GRU curve
were chosen after inspection and are identified as exploratory in the report.
