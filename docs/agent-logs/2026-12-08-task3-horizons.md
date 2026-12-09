# 2026-12-08 — Task 3 forecast horizons

## Work and tooling

Codex extended the monitor training, scoring and audit pipeline. The models
agent operates the leased workers and plots. The data agent independently
checks labels and sensitivity. See the [report](../experiments/task3-horizons.md).

## Agent failures and corrections

An initial suggestion to refit the clock for absorbing-state sensitivity
would have changed both model and support. The implementation holds it fixed.

## Human diagnosis and implementation

The user requested persistent future state supervision. No manual label review
is claimed.

## Verification and evidence

Fifteen targeted CPU tests passed in the locked training environment. These
include forecast training, checkpoint evaluation, exact boundaries and masks.
The data agent verified all 2,000 timestamp arrays equal frame index / 20.

## Remaining limitations

Results pending. Retrospective annotations and previously studied splits limit
generalization claims.

## Audit correction

The first original 3.2 s post-test audit tried to print the legacy coverage
field, which is absent for forecasts. Commit cd6dfad removed that console
lookup. The metric calculations, checkpoints and predictions are unchanged.
Extended both CPU integration cases to exercise validation sealing and full
post-test audit. All 15 targeted tests passed again. Production audits use
that corrected script in a separate worktree.
