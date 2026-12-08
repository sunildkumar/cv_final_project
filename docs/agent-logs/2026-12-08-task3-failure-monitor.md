# 2026-12-08 — Task 3; failure monitor

[PR 48](https://github.com/sunildkumar/cv_final_project/pull/48)

## Work and tooling

The training agent implemented the causal monitor and evaluation. The data
agent supplied provisional Gemini labels and reviewed masks. The model agent
runs leased workers and independently checks the analysis.

## Agent failures and corrections

The first annotation validator used binary floating-point multiplication
before ceiling. Switched to decimal arithmetic to preserve exact frame ties.
The first production freeze audit could not yet read the final Transformer
metrics file through shared storage. It stopped before sealing selections.
After confirming both hosts saw the file, the agent repeated the unchanged
audit. It passed before any held-out scoring was released.

## Human diagnosis and implementation

Sunil requested zero-shift failure monitoring. No human label verification
or manual implementation is claimed.

## Verification and evidence

The default CPU suite passed 183 tests with 28 optional skips. Eleven targeted
tests passed in the locked CPU training environment. The training agent ran
the smoke audit after all nine fits. The model agent independently reconstructed
the labels and checked the predictions and alert metrics. The post-test audit
reproduced all nine exports. W&B test summaries initially lacked indexed
metrics. Once available, all 18 finished run summaries matched the local
metrics within 1e-6 tolerance. See the [monitor report](../experiments/task3-monitor.md)
for the frozen protocol and run evidence.

## Remaining limitations

Gemini labels reflect retrospective judgment. One seed and one task.
