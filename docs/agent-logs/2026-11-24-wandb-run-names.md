# 2026-11-24 — W&B run names

PR: https://github.com/sunildkumar/cv_final_project/pull/10

## Work and tooling

Codex used shell tools, apply_patch, and the GitHub connector to document explicit,
interpretable W&B run names in `AGENTS.md`. The convention identifies stage,
model, dataset/task, experiment variant, seed, and independent attempt, with
inapplicable fields omitted. The example is illustrative, not a project choice.
Related experiments use consistent labels; resumed runs preserve their names.
Full reproducibility details remain in run metadata.

## Agent failures and corrections

No agent failure was observed during this change.

## Human diagnosis and implementation

The user requested names that make runs identifiable in the W&B dashboard.
No human review of the resulting instructions is recorded yet.

## Verification and evidence

- Created a new branch from the fetched `main` after the earlier PR was merged.
- `git diff --check` passed, and the diff was inspected for scope and clarity.
- Tests were not run because this change only updates documentation.

## Remaining limitations

These instructions guide future run creation; they do not rename existing runs
or enforce naming in code. No W&B run was created or resumed for this change.
