# 2026-12-08 — Streaming replay

## Work and tooling

Codex implemented CPU replay using cached features, PyAV and Pillow. The
model is fixed by validation AP. Held-out illustrations are deliberately
selected to show contrasting outcomes in the same initial scene.

## Agent failures and corrections

No verification failures recorded yet.

## Human diagnosis and implementation

No manual onset verification is claimed.

## Verification and evidence

Pending replay checks. See the [report](../experiments/task3-replay.md).

## Remaining limitations

Replaying decoded features does not measure live encoder latency.
