# 2026-11-25 — Extended S5 training

PR [#25](https://github.com/sunildkumar/cv_final_project/pull/25)

## Work and tooling

Sunil authorized the longer S5 fits with the sustained-overfit stopping rule.
Codex agents added the optional Lightning callback and extended the worker,
evaluator, and report auditor. The coordinator replayed the rule against 20
previous curves, pinned the four balanced-2× sizes, and checked the source
cache, CUDA runtime, W&B account, and assigned GPUs.

## Agent failures and corrections

The first proposed thresholds would have stopped six earlier 60-epoch runs
and missed two later validation minima. The conservative rule required
three confirming blocks and a 10% validation deterioration. Its retrospective
replay stopped one of the 20 earlier runs after its best checkpoint.

## Human diagnosis and implementation

Sunil identified room for longer training in the loss curves and requested a
stopping rule for sustained overfit. The longer runs use the same split, cache,
seed, and balanced-2× model settings as the 60-epoch references.

## Verification and evidence

The callback passed CPU tests that cover matching epoch metrics, reset behavior,
budget ceilings, and preservation of the lowest-error validation checkpoint.

All four 120-epoch fits and four held-out evaluations passed. The independent
auditor recomputed the stopping rule from the CSV traces and found zero
absolute train/validation pixel error differences for the first 60 epochs
versus the archive. The base CPU suite passed 117 tests with ten skips. The
encoder CPU suite passed 221 tests with one skip. The focused Lightning and
artifact tests passed 26. The [experiment report](../experiments/s5-extended-training.md)
links the eight online W&B runs and the exact run plan.

## Remaining limitations

The comparison uses one training seed and the synthetic split from S5.
