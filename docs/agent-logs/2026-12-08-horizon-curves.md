# 2026-12-08 — Horizon curves

## Work and tooling

The training agent implemented the forecasting protocol. Codex deployed
the pinned checkout, queued six leased workers in tmux, and implemented AP
plots and paired scene intervals. The data agent owns independent checks
and the common-support sensitivity analysis.

## Agent failures and corrections

No launch failure observed at the initial check. Worker claims use shared
atomic directory creation. NFS delayed visibility of two worker logs on
the first host. Direct inspection on the second host confirmed both workers.

## Human diagnosis and implementation

The user requested the horizon sweep. No human verification is recorded.

## Verification and evidence

CPU fixtures check ties, scene multiplicity, undefined bootstrap samples
and omission of zero-horizon auxiliary variants. Results pending.

[PR #59](https://github.com/sunildkumar/cv_final_project/pull/59) includes
the [analysis report](../experiments/horizon-curves.md). The first post-test
audits encountered a stale coverage field in the training agent's print
statement. The agent fixed the display at cd6dfad. Codex reran both audits
from a separate checkout, preserving the pinned fit revision and original
failure logs. Both 3.2-second and zero-second cohorts passed. Two extra CPU
queues helped finish the original 3.2-second tests during a staggered freeze.

The moderate 0.8 s validation audit stopped before sealing when a repeated
reset logit produced sigmoid probabilities differing by 5.96e−8. The
training agent traced this to float32 rounding. Audit revision f60afe3
bounds the spread by one float32 epsilon and still requires identical alert
decisions. Codex preserved the original failed log, restarted the audit
queue from the affected group and kept all predictions unchanged. The
analysis now separately recomputes static AP after enforcing exact scene
ties. A report generator initially escaped line breaks literally. The
Markdown tables and PR body were corrected.

All 12 groups passed both gates. Codex checked 112 completed fit and test
pairs and inspected all eight rendered figures. Three CPU fixtures passed,
including validation-only selection and exact onset exclusion. The final
report identifies the added selected-model and reset sensitivity checks.
No human review is implied.
