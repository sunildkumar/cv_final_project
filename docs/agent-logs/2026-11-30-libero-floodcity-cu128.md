# 2026-11-30 — LIBERO floodcity CUDA 12.8

PR [#30](https://github.com/sunildkumar/cv_final_project/pull/30)

## Work and tooling

Sunil asked for a server compatibility PR on top of Aditya's LIBERO collection
PR #29. Codex pinned the isolated server environment to CUDA 12.8 wheels, regenerated
the lock with uv 0.11.17, updated the lock test and runbooks, and ran a bounded
compatibility check on floodcity.

## Agent failures and corrections

The first local core and encoder suites failed at the old test that required
Torch from PyPI. The test now checks CUDA 12.8 wheels and runtime packages and
the separate CPU TorchCodec source. Both suites passed afterward.

## Human diagnosis and implementation

Aditya authored the collection code and handoff in PR #29. Sunil requested
this compatibility change. No human runtime verification is recorded yet.

## Verification and evidence

- Core CPU suite passed 158 tests with 17 skips.
- Encoder CPU suite passed 296 tests with two skips.
- Hub CPU suite passed 29 tests with one skip.
- All four locked project checks and `git diff --check` passed.
- A clean Linux install, CUDA preflight, three CUDA operations, EGL render,
  task inventory, and one neutral LIBERO step passed on an A100.
- [Server qualification, commands, and raw artifact locations](../experiments/libero-floodcity-cu128-qualification.md)

## Remaining limitations

The check covered one x86-64 server and one GPU. The pretrained pi0 pilot,
collection, and publication were outside this qualification.

## Follow-up pilot verification

Sunil authorized the six-video pilot on GPU 0. The initial run stopped after
loading the pi0 weights because its processor needs the gated PaliGemma
tokenizer. Sunil requested model access, and Codex verified the existing
server login before retrying with a fresh output directory. The retry
collected two natural successes and four natural timeouts in six attempts.
Codex verified recorded outcomes, decoded videos, and the six-row local
VideoFolder release. GPU 0 was released. See the
[pilot report](../experiments/libero-pi0-collection-pilot.md) for method,
evidence, remaining limitations, and both raw run locations.
