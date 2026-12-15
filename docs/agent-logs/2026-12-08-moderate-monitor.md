# 2026-12-08 — Moderate monitor

## Work and tooling

Codex implemented the static DINO control and extended matrix and audit tooling.
The data and encoder agents own collection and feature extraction. The parent
coordinates annotations. See the [protocol and report](../experiments/moderate-monitor.md).

## Agent failures and corrections

The initial implementation assumed reset caches used ordinary clip geometry.
The encoder agent confirmed one frame and zero stride. The plan now checks both.

## Human diagnosis and implementation

No manual review of provisional onset times is recorded here.

## Verification and evidence

Local locked training environment, CPU. Task 3 matrix and training tests passed
(12), including a constant score under dropout, malformed reset input rejection,
grouped split checks and fit-to-test integration.

## Remaining limitations

Production validation and scoring pending. Automated tests do not verify labels.

## Original control update

The reset smoke, selection freeze and post-test audit passed at e2a222b.
All 2,910 test window scores were identical within their respective scenes.
The first local SSH push failed authentication and the authenticated GitHub
HTTPS push succeeded. Moderate results are still pending.

## Moderate completion

The first coverage preflight correctly rejected the incomplete incremental
annotation file. No fit used that file. Verified the final label digest,
annotation identity, exact onset rounding and group membership after the
data and encoder agents released their audits. All ten fits ran under UUID
leases on the six authorized Bumbershoot GPUs. Validation replay verified
selection hashes before any held-out scoring. Four CPU queues scored test.
Post-test audit passed, all 20 W&B logs reported sync, and reset scores tied
within each of 30 held-out scenes. See the linked report for provenance,
counts, W&B links and remaining single-seed and provisional-label caveats.
