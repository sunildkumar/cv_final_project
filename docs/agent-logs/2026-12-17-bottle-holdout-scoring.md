# 2026-12-17 — Bottle held-out scoring; Assessment execution

## Work and tooling

H2 implements and integrates the frozen scoring, checks the archived checkpoints
and normalizers, and calculates paired whole-scene estimates. H1 handles
enrollment and extraction, H3 handles Qwen inference, and the coordinator
controls release. Codex agents use Python, Git, SSH and the existing locked
runtime.

## Agent failures and corrections

The first CPU replay rejected the repeated-frame archive because the scorer
had selected matched windows in raw order. The existing training archive
concatenates train and validation positions. The scorer now uses its original
cohort loader. The independent reviewer also requested explicit floating
output arrays for the confusion-derived ratios.

## Human diagnosis and implementation

The owner specified the complete candidate slate, the fresh cohort, and
authorized idle hardware. No manual code review by a teammate is recorded yet.

## Verification and evidence

Development replay attempt 01 failed before model evaluation. No fresh data
has been accessed by H2. The archived inputs were verified against their
preflight receipt before the failure.

## Remaining limitations

Development replay, integrated freeze, independent review, assessment execution,
and consolidated reporting remain pending.
