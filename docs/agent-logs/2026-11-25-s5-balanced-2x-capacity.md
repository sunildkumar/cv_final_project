# 2026-11-25 — S5 balanced 2× capacity

PR [#24](https://github.com/sunildkumar/cv_final_project/pull/24)

## Work and tooling

Sunil requested a roughly twofold parameter increase, with both width and depth
increasing. Codex agents extended the existing guarded worker, checkpoint
evaluator, and report auditor. The coordinator used the best validation setting
per architecture from the two earlier studies and checked actual parameter
counts before launch. Both GRUs use the same 344-wide, three-layer backbone.

## Agent failures and corrections

No failures have been recorded in the completed offline checks.

## Human diagnosis and implementation

Sunil chose the scaling target and previously authorized the four floodcity
GPUs. No human results review has been recorded.

## Verification and evidence

The worker checks the reference count and actual scaled count before fitting.
Offline checks covered the original, joint, and scaled plan modes and rejected
invalid capacities. The plan preserves the S5 source, cache, splits, and
60-epoch training budget.

All four 60-epoch fits and the four held-out evaluations passed the
artifact audit. The base CPU suite passed 116 tests with ten skips.
The encoder CPU suite passed 220 tests with one skip. The
[standalone report](../experiments/s5-balanced-2x-capacity.md) links the
eight online W&B runs and records the exact reproduction plan.

## Remaining limitations

The comparison uses one training seed and the same synthetic split as S5.
