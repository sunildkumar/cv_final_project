# 2026-11-25 — S5 width and depth ablation

PR [#22](https://github.com/sunildkumar/cv_final_project/pull/22)

## Work and tooling

Sunil asked to increase width and depth for all four S5 architectures and
authorized all four floodcity GPUs. Codex agents added shape controls, the four
guarded Lightning queues, a validation checkpoint auditor, and the test launcher.
The coordinator verified the source and cache digests, W&B team access, and the
four assigned A100 boards before starting the pinned campaign.

## Agent failures and corrections

The initial scope covered the transformer alone. Sunil clarified that all four
architectures should be included before any GPU runs started. The W&B host was
verified against the existing S5 runs and pinned to the team's Forge endpoint.

## Human diagnosis and implementation

Sunil chose the architecture coverage and GPU scope. There is no recorded human
review of the run results.

## Verification and evidence

- Twelve targeted CPU training tests passed, including width and depth overrides
  for all four models and legacy checkpoint restoration.
- Six CPU report tests passed across the capacity and S5 result auditors.
- Shell syntax and preflight checks passed. The held-out preflight refused a
  manually altered fixture checkpoint.
- The actual campaign at `~/cv_final_project/outputs/s5-size-ablation.ilFlVf`
  started all four original-size fits after per-device CUDA qualification.
  Its execution revision is `8301f212294cdad02deca328c6737eae953d9d9b`.

- All 12 fits passed the validation audit. All four selected checkpoints
  completed online W&B test evaluation. Parameter counts, validation scores,
  test scores, and reproduction commands are in the
  [standalone report](../experiments/s5-size-ablation.md).

## Remaining limitations

The full comparison uses one seed and the original synthetic split.
