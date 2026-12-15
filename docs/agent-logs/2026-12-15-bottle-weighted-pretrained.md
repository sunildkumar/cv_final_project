# 2026-12-15 — Bottle weighting; Pretrained prediction

## Work and tooling

Root orchestrates independent jobs, GPU admission and result review. Sol
horizons implements linear importance weighting. Sol physical implements
pretrained predictor adaptation. Sol scale3 audits the existing collection.

## Human diagnosis and implementation

Sunil proposed weighting embedding loss with linear classifier coefficients
and retained the vision-only constraint. Compare a true importance vector
with a shuffled vector to separate feature identity from changing loss scale.

## Agent failures and corrections

Record execution and verification problems as encountered.

## Verification and evidence

Use the continuous development cache only, with 700 training scenes and
30 validation scenes. No assessment or action inputs. Hold visual history
for future work. Protocols and result links will be recorded here.

F2 contract before launch: frozen H40 candidate profiles as in 4bab4cd,
train-only centered three-logit L2 future coefficients normalized to unit
mean. Fixed linear oracle 20, residual predictor 15, head 19 epochs,
seeds 2026–28. Compare uniform, permuted and weighted paired macro-F1 on
the same 1,429 windows, 2,000 scene bootstrap draws. Use training only
for normalization and parameter estimates, no validation selection.
