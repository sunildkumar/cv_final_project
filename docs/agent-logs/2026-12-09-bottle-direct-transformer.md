# 2026-12-09 — Bottle placement; Direct Transformer

PR: [#75](https://github.com/sunildkumar/cv_final_project/pull/75)

## Work and tooling

Codex implemented the direct control and prepared its execution on the two
admitted local GPU server slots using the project's frozen V-JEPA 2 features.
A second agent was assigned to independently review the development selections
before any held-out scoring. See the [experiment protocol and report](../experiments/bottle-direct.md).

## Agent failures and corrections

The first CPU invocation used the nonexistent target `make test-encoder-cpu`.
Reading the Makefile identified `make test-encoder` as the correct target.
No code or configuration changed to recover from that invocation.

## Human diagnosis and implementation

No human implementation or walkthrough is recorded yet.

## Verification and evidence

The protocol was recorded in commit `2d42532` before fitting. Nine focused
CPU tests passed with `make test-encoder`. The full optional-encoder CPU suite
reported 318 passed and five skipped. The plain test lane omitted the
Torch-dependent direct tests because Torch is an optional dependency. Both GPU
admission records and online W&B startup were verified in the dedicated server
run at source `a9790ce`.

The development jobs exited successfully and sealed all five checkpoints.
The independent development reviewer recomputed minimum validation BCE,
stopping, thresholds, split statistics and scaling from the recorded
data. It checked all checkpoint hashes and sampled CPU replay. The
orchestrating agent cleared held-out scoring only after this review.
Independent held-out verification reconstructed all reported metrics,
bootstrap draws and exact reference arrays, and replayed a sample of
test logits with FP32. Both review receipts and the result seal are
identified in the [experiment report](../experiments/bottle-direct.md).

## Remaining limitations

The same assessment scenes informed earlier studies. The end-to-end direct and
two-stage dynamics classifiers differ in supervision and training exposure.
