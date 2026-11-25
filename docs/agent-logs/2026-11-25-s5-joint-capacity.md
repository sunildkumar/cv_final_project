# 2026-11-25 — S5 joint width and depth

PR [#23](https://github.com/sunildkumar/cv_final_project/pull/23)

## Work and tooling

Sunil clarified that the width and depth increases should be applied together
for every model. Codex agents reused the S5 Lightning runner and adapted the
guarded queues, test binding, and report generator to the four joint settings.
The coordinator checked GPU occupancy, installed the existing locked training
environment in a dedicated server checkout, and verified W&B access.

## Agent failures and corrections

The earlier ablation treated width and depth independently. The joint study
uses both increases in the same fit and keeps the earlier runs for comparison.

## Human diagnosis and implementation

Sunil specified the joint comparison and previously authorized the four
floodcity GPUs.

## Verification and evidence

The offline worker checks accepted the approved plans and rejected mixed modes,
extra variants, and incorrect dimensions. The evaluator rejected an altered
checkpoint and an incorrect joint depth. The report tests cover both the original
capacity protocol and the joint ordering and binding.

The base CPU suite passed 115 tests with 10 skips. The encoder CPU suite
passed 219 tests with one skip. All four 60-epoch GPU fits and four
post-binding test evaluations completed. Their eight online W&B links
are in the [standalone report](../experiments/s5-joint-capacity.md).

## Remaining limitations

The comparison uses one seed and the synthetic acceleration split from S5.
