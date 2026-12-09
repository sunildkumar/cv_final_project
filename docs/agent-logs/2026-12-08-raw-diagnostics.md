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

[PR #63](https://github.com/sunildkumar/cv_final_project/pull/63) contains
the independent audit and plots. Three CPU tests passed. All three tiny
fits passed independent checks of clip support, labels, per-example BCE,
class/episode weighting, AP, checkpoint selection, shared initialization
and matched token-arm RNG histories. The tiny plot was inspected. The
throughput comparison did not support increasing microbatch size.

Before production launch Codex found that the staged pooled CLI argument
was a string while the loader required a Path. The training agent was
notified before deployment.
