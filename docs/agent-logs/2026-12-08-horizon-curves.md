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
