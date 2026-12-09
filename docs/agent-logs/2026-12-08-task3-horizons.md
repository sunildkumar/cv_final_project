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

## Reset precision

The moderate 0.8 s validation audit initially rejected the final score of
one reset episode. The model broadcasts a single logit before the packed
float32 sigmoid. On BS1 an identical scalar repeated 65 times reproduced
both observed probabilities, 0.4473113715648651 and 0.44731131196022034,
in different sigmoid lanes. Both fall below the 0.45237 threshold. Audit
f60afe3 permits at most float32 epsilon difference from the first score
and still requires identical threshold decisions. The repeated audit passed.
No fits, thresholds or raw exports changed. Added regression coverage for
both a tiny crossing and a larger drift with no crossing.

## Completed campaign

All 112 fits, 12 group seals, 112 tests and 12 post-test audits completed.
Verified 224 W&B sync messages and distinct run links. All GPU leases were
released. The expanded local CPU suite passed 16 tests. The sensitivity
agent found the observed-only false-alarm count substantially understated
alarms over complete active trajectories. The report calls this out.
