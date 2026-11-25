# 2026-11-24 — Synthetic acceleration results

PR [#19](https://github.com/sunildkumar/cv_final_project/pull/19)

## Work and tooling

Codex coordinated the pinned Lightning campaign on floodcity. The artifact
auditor wrote the [separate experiment report](../experiments/s5-synthetic-acceleration.md).
The merged cache uses the recovered and two-GPU encoder paths from PR #18.

## Agent failures and corrections

Floodcity's configured W&B credential lacked project team membership.
The campaign retained offline W&B bundles and local CSV metrics.

## Human diagnosis and implementation

Sunil set the data split sizes, chose Lightning, and authorized the GPU
cutover. No human results review has been recorded.

## Verification and evidence

The continuation completed the cache checks, four validation-selected fits,
fixed test evaluations, two baselines, report audit, and three fixed-example
playbacks. The separate experiment report records the evidence.

## Remaining limitations

The comparison used one seed and controlled synthetic motion. Online W&B
upload awaits team access.
