# 2026-12-15 — Bottle paper tickets

[Draft PR #91](https://github.com/sunildkumar/cv_final_project/pull/91)

## Work and tooling

Sunil specified written P0 and P1 paper tickets with development scaling
paused and the fresh holdout reserved for the last evaluation. He then
approved four extensions for the literature review PR and deferred
specialized prediction targets. Codex used local repository searches to
compare the proposed work with the validation, audit and collection
reports. One agent drafted and verified the
[literature review](../bottle-literature.md). A second agent wrote the
[paper tickets](../experiments/bottle-paper-tickets.md), updated the
[backlog](../bottle-forecasting-backlog.md), and integrated the review
in a separate worktree created from the current GitHub main.

## Agent failures and corrections

The initial SSH and HTTPS Git probes could not resolve GitHub from the
network-restricted shell. The approved HTTPS path with the GitHub CLI
credential helper verified and fetched main. No scientific claims were
inferred from the network failures.

## Human diagnosis and implementation

Sunil provided scope and selected the ablations. No human implementation
or completed review of this change is recorded.

## Verification and evidence

The development counts come from the streaming pilot and the fresh cohort
counts come from the tracked collection audit. The isolated checkout passed
ticket ordering, ablation IDs, local Markdown links and anchors, and
whitespace checks. The staged and committed diffs contained four Markdown
paths. The GitHub connector confirmed that PR #91 is open as a draft.
No experiments, extraction, training, inference or held-out access took
place.

## Remaining limitations

Qwen compatibility and resource requirements await qualification if the
ticket is authorized. The fresh holdout requires the frozen evaluation and
explicit release before streaming extraction or scoring.
