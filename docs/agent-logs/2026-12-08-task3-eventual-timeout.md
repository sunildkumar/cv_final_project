# 2026-12-08 — Task 3; eventual timeout

[PR 46](https://github.com/sunildkumar/cv_final_project/pull/46)

## Work and tooling

The training agent implemented early timeout targets, fixed-time checkpoint
selection, scoring and the freeze audit. The data agent independently audited
receipts and reviewed the masks. The model agent coordinates leased execution.

## Agent failures and corrections

An initial draft labeled every active clip. The orchestrator clarified the
first 12 origins before launch. Both classification and auxiliary origins
now stop at frame 191. The original completion audit rejects timeout plans.

## Human diagnosis and implementation

Sunil requested eventual outcome prediction. No human code review is recorded.

## Verification and evidence

Seven targeted CPU tests passed in the locked training environment, including
terminal masking, post-cutoff targets, tied AUROC and frozen evaluation.
The training agent ran the pre-test audit and sealed all nine checkpoint
selections before the model agent launched scoring. The post-test audit
passed. A separate pairwise ranking calculation reproduced all 45 learned
test AUROCs with ties worth half credit. Thresholded decisions reproduced
balanced accuracy. W&B initially returned empty summaries during indexing.
After indexing, all 18 finished run summaries matched the exported metrics
within 1e-6 tolerance. The model agent reports paired uncertainty in PR 47.
See the [protocol and report](../experiments/task3-eventual-timeout.md).

## Remaining limitations

Single task and training seed. The episode cap defines noncompletion.
