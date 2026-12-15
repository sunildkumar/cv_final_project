# 2026-12-15 — Bottle cache; Spatial probes

PR: pending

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
