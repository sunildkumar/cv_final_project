# 2026-12-16 — Paper results; Experiment timeline

## Work and tooling

The user requested a single chronological list of experiments and then requested a pull request. Codex delegated the timeline to a subagent, which compared the existing results indexes against experiment reports, local run records, and Git history. The PR adds the timeline and links it from the paper results guide.

## Agent failures and corrections

The first draft gave the early Qwen3.6 pilot score without distinguishing a run handoff from primary scoring evidence. The published entry identifies the handoff and the missing primary artifacts.

## Human diagnosis and implementation

No human diagnosis, implementation, or independent verification is recorded for this PR.

## Verification and evidence

Checked the 84 sequential entries, relative Markdown links in the changed documents, and staged diff whitespace. Spot-checked split and metric labels against the reports for synthetic VLM, Gaussian label smoothing, streaming warning replay, and the later Qwen validation sweep. No training, evaluation, or test suite was run for this documentation update.

## Remaining limitations

Dates reflect approximate execution order for campaigns that overlapped. The early Qwen3.6 pilot has a reported score but no independently verified primary score artifact.
