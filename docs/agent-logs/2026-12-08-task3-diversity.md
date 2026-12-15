# 2026-12-08 — Task 3; Diversity

## Work and tooling

Sunil requested the controlled diversity pilot. Codex agents implemented placement and orchestration, native policy noise and analysis, and simulator observables. The instrumentation agent reviewed reset and terminal capture and checked the pinned drawer limits. Git, SSH, tmux, uv, pytest and MuJoCo were used.

## Failures and verification

An exploratory simulator import tried automatic asset discovery. Subsequent checks used the pinned assets explicitly. CPU simulator placement passed one smoke check at each bound. The initial integrated CPU suite passed 189 tests with 27 skipped. These checks do not establish policy quality. No human verification recorded.

[PR #52](https://github.com/sunildkumar/cv_final_project/pull/52) · [Experiment](../experiments/task3-diversity.md)

Four additional schedule and proposal tests passed. The instrumentation agent checked all nine fields in the first real receipt. The sampling agent independently verified native equivalence. The qualification audit passed all six receipts. Six detached workers launched only after qualification and fresh GPU checks.

The full local CPU suite passed 193 tests with 27 skipped. All 300 pilot receipts passed the replay and artifact audit at 168659e. No collection worker failed. The separate analysis agent reviewed the paired outcomes.

The sampler agent initially inspected Transformers, then verified the pinned LeRobot implementation before coding. CPU fixtures passed. The qualification videos and both NPZ files were byte-identical for native and explicit scale 1. See the [paired analysis](../experiments/task3-diversity-analysis.md).
