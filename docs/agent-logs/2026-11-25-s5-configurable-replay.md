# 2026-11-25 — S5 configurable replay

PR: [#27](https://github.com/sunildkumar/cv_final_project/pull/27)

## Work and tooling

Sunil requested a fresh four-model replay and a reusable script. Codex
coordinated three agents to implement the script, frozen-checkpoint inference,
and the renderer and playback controls. The coordinating agent ran inference
on the shared server, rendered the MP4 locally from the numeric artifact,
and recorded experimental evidence.

## Agent failures and corrections

No implementation failure was observed in verification.

## Human diagnosis and implementation

No human code review or implementation is recorded for this change.

## Verification and evidence

- `make test PYTEST_ARGS=-q` passed 119 tests with 12 skips.
- `make test-encoder PYTEST_ARGS=-q` passed 225 tests with one skip.
- `bash -n scripts/s5-replay.sh` and `git diff --check` passed.
- The real replay ran on A100 GPU 0 at all 38 test cutoffs. The first cutoff
  matched all four saved test predictions exactly. The GPU lease was released
  after inference. Local rendering produced a 161-frame H.264 MP4 and a decoded
  midpoint frame showed all four forecast panels.
- [Method, reproduction commands, and results](../experiments/s5-240-epoch-replay.md)

## Remaining limitations

The displayed windows are from one synthetic test trajectory. Aggregate
performance is documented in the 240-epoch campaign report.
