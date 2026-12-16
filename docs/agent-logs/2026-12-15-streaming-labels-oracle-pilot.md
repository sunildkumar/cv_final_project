# 2026-12-15 — Streaming labels; Oracle pilot

## Work and tooling

Codex coordinated the GPU orchestration skill workflow, independent counts,
training protocol, remote CPU execution and acceptance. Sol agents labels
and streamfit implement target generation and fitting respectively.

## Agent failures and corrections

Our initial sampling plan stopped at native success. Independent enumeration
found just 42 training and 3 validation completion windows because release
often follows native success. Use the recorded continuation until the first
confirmed modified event, yielding 4,288 and 228 respectively.

The initial inventory let a gripper closure after release override stable
placement in scene 581 attempt 2. We limited pickup misses to pre-release,
added a regression test and rechecked all counts before fitting. The final
training completion count is 4,292. Validation remained unchanged.

## Human diagnosis and implementation

Sunil inspected three clips and selected first unrecovered miss at 15 cm.
The [review](../experiments/bottle-continuous-cache.md#human-review) is qualitative.

## Verification and evidence

See [pilot](../experiments/bottle-stream-pilot.md). All 80 epochs completed and synced. The locked CPU suite passed 553 tests with 9 skips. Independently recomputed confusion matrices and macro-F1 from saved rows.

## Remaining limitations

Retrospective misses depend on recorded follow-up. Test stays sealed.
