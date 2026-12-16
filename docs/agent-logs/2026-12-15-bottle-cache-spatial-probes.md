# 2026-12-15 — Bottle cache; Spatial probes

PR: [#83](https://github.com/sunildkumar/cv_final_project/pull/83)

## Work and tooling

Codex coordinates the cache pilot, joins telemetry and checks results. Three
GPT-6.2 Sol subagents own the grasp audit, spatial probes and streaming API.
Tools include Git, SSH, uv, pytest and W&B.

## Agent failures and corrections

Initial assignments were interrupted and reassigned to Sol at Sunil's request.
The initial probe design left the large activation means intact. Train-only
standardization was requested before fitting.

## Human diagnosis and implementation

Sunil asked to evaluate spatial information before further extraction and to
allow recovery after a missed grasp. Grasp review remains pending.

## Verification and evidence

The original development cache freeze passed sha256sum checks on Floodcity.
Three synthetic loader tests passed locally. See the
[pilot protocol](../experiments/bottle-cache-pilot.md).

## Remaining limitations

No test scoring, new embedding extraction or adopted failure rule in this pilot.

The initial fccdbfb alignment check stopped on a 0.00014287 difference. The
8a4472e retry checks the FP16 rounding bound while counting failures of the
original check. The Sol streaming agent reviewed the alignment and probe code.
The first full local test hit a sandbox block on PyTorch shared-memory sockets.
The unsandboxed retry passed 498 with 9 skipped. Three additional sensitivity
tests passed. The [grasp audit](../experiments/bottle-grasp-audit.md) contains
the observed counts and near-threshold limitations. Codex inspected sample
frames and matched every review video's length to its receipt metadata.

All 8,794 join keys and the aligned data digest matched before fitting.
The local W&B smoke could not open a sandbox socket. Remote online tracking
succeeded, and the six arms completed all 120 planned epoch records. Codex
recalculated all seven primary validation scores from saved predictions and
bootstrapped paired differences by scene. See the pilot report for measurements.
