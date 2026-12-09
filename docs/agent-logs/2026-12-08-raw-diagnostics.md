# 2026-12-08 — Raw token diagnostics

## Work and tooling

The data agent owns token extraction. The training agent implements the
models and metrics. Codex owns leased GPU deployment, independent validation
checks and Matplotlib diagnostics. The [plan](../experiments/raw-diagnostics.md)
records the comparisons before fitting.

## Agent failures and corrections

No experiment has launched at the time of the initial plan.

## Human diagnosis and implementation

No human verification is recorded.

## Verification and evidence

Pending implementation and runs.

Before launch the orchestrator corrected two mistaken assumptions in the
first draft. The primary checkpoint criterion is first maximum validation
pre-onset AP. The effective batch is 64, with microbatch size eight and
gradient accumulation. No data were fit under the superseded draft.
