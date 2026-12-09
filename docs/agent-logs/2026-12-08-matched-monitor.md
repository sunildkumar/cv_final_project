# 2026-12-08 — Matched monitor

## Work and tooling

The training agent owns fitting and the selection gate. Codex implemented
a separate CPU analysis of exported test scores. The analysis reconstructs
active labels and compares models within the same scene and cutoff.

## Agent failures and corrections

No live results were used to develop the matched comparison. A local wiring
fixture temporarily pointed the reset input at existing latest-image scores
to exercise file parsing before reset scores existed. Its outputs are
excluded from evidence. The final check requires constant reset scores per scene.

## Human diagnosis and implementation

No human review of these calculations is recorded.

## Verification and evidence

Two CPU fixtures passed, covering tied AP, pair ties, excluded unmatched
groups and scene weighting. Production checks pending.
