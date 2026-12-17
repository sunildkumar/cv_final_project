# 2026-12-16 — Paper results; Experiment timeline

[PR #97](https://github.com/sunildkumar/cv_final_project/pull/97)

## Work and tooling

The user requested a single chronological list of experiments and then requested a pull request. Codex delegated the timeline to a subagent, which compared the existing results indexes against experiment reports, local run records, and Git history. The PR adds the timeline and links it from the paper results guide.

## Agent failures and corrections

The first draft gave the early Qwen3.6 pilot score without distinguishing a run handoff from primary scoring evidence. The published entry identifies the handoff and the missing primary artifacts.

## Human diagnosis and implementation

No human diagnosis, implementation, or independent verification is recorded for this PR.

## Verification and evidence

Checked the 84 sequential entries, a source link on every entry, report paths and section anchors, and staged diff whitespace. Spot-checked split and metric labels against the reports for synthetic VLM, Gaussian label smoothing, streaming warning replay, and the later Qwen validation sweep. No training, evaluation, or test suite was run for this documentation update.

## Remaining limitations

Dates reflect approximate execution order for campaigns that overlapped. The early Qwen3.6 pilot has a reported score but no independently verified primary score artifact.

### Early Qwen pilot evidence

The December 2, 2026 LIBERO run handoff reported that unquantized Qwen3.6-35B-A3B scored all 36 clips in a balanced validation pilot on four RTX 3090s and reached .796 macro AP. The campaign notes corroborate the planned validation-only pilot and device configuration but do not contain the result. The primary predictions, split manifest for the pilot, and metric output were unavailable for independent verification. This small balanced pilot used different evaluation support from the nine-task held-out comparisons.
