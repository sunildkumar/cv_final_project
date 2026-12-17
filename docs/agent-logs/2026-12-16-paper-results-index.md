# 2026-12-16 — Paper results index

PR [#96](https://github.com/sunildkumar/cv_final_project/pull/96).

## Work and tooling

Sunil requested an evidence index for paper writing. Codex divided
the first pass among agents for the earlier experiments, the bottle
experiments, and the cross-index guide and coverage audit. The publication
pass prepared three portable Markdown indices and a repository entry
point in a dedicated Git worktree. The experiment reports and
existing Agent Logs supply the numerical and workflow evidence.

## Agent failures and corrections

The local draft linked ignored OpenRouter outputs and paper-writing
materials from a separate branch. The publication pass removed those
dependencies and used the tracked OpenRouter report. The initial coverage
scan also found two branch-specific protocol reports missing as direct
references. Both were linked before publication.

## Human diagnosis and implementation

Sunil defined the scope and asked for a standalone documentation PR.
No human implementation or review is recorded for this change.

## Verification and evidence

A Python audit resolved 156 repository-relative links and heading anchors
and confirmed coverage of all 102 tracked Markdown experiment reports on
main at `2b27ea4`. The completed OpenRouter table was checked against the
merged report from PR #37. The locked CPU suite ran with
`make test PYTEST_ARGS=-q` and finished with 362 passed and 74 skipped. No experiment,
model fit, server operation, or holdout access was performed for the
indexing work.

## Remaining limitations

The index summarizes evidence under its original splits and protocols.
Use the underlying reports and artifacts when citing or reproducing a
result. Access to some linked external artifacts depends on account
permissions.
