# 2026-12-01 — LIBERO main; Branch cleanup

PR: https://github.com/sunildkumar/cv_final_project/pull/35

## Work and tooling

Aditya requested consolidation of recent merges into main and cleanup of PRs
and branches. Codex inspected Git ancestry, PR bodies/base branches, Agent Logs,
experiment reports and the published Hub card. No subagents, server jobs,
training, uploads or dataset mutations were used. Tools: Git/GitHub CLI,
shell, uv and CPU pytest.

PR #29 merged into main before stacked PR #30 merged into its feature branch.
PR #30's merge subsequently reached main, then PR #33 reverted its CUDA 12.8
compatibility change. PRs #31 and #32 merged into the compatibility branch,
leaving their collection/publication work outside main. Aditya explicitly
confirmed restoring CUDA 12.8 and consolidating the complete working stack.
This branch reapplies the reverted change and merges exact source head
`8209f3a6b99a9f83809dbfe94c07d54eae8cbc0f`, preserving original commits.

Current documentation now links the verified Sunil namespace and distinguishes
1,073 published attempts, 923 after filtering task 4, and 900 quota-selected
videos. Aditya's decision permits downstream filtering of task 4; this cleanup
does not change published records, labels, split assignments or experiment code.

## Agent failures and corrections

The first running-summary call used the wrong heading structure and was rejected;
the corrected call succeeded. No Git conflicts occurred during restoration or
consolidation. A lock-check attempt through uvx tried to resolve the pinned uv
package and failed because sandbox DNS was unavailable. Checks then passed
offline through the installed uv and normal cache; no lockfile was modified.

## Human diagnosis and implementation

Aditya reported the completed publication and confirmed that the recent CUDA
revert should be undone. He also supplied the per-task summary and the decision
to preserve task 4 publicly while permitting downstream exclusion. No human
code implementation or code review during this cleanup is claimed.

## Verification and evidence

- Before editing current documentation, the consolidated Git tree matched the
  latest stacked publication branch exactly (`git diff` empty).
- Git ancestry includes the exact merged heads of PRs #29, #30, #31 and #32.
- `git range-diff` showed both commits on `codex/libero-nine-task-release`
  are patch-equivalent to the corresponding integrated commits. Its original
  head will nevertheless be preserved in an archive tag before branch removal.
- All pre-existing PRs were merged or closed; none was open at audit time.
- The Hub card confirms 1,073 trajectories, all ten tasks and no interventions.
  Detailed outcomes are archival evidence in the integrated experiment report;
  this cleanup did not download/re-audit payloads or rerun experiments.
- A pre-cleanup inventory of branch names and exact heads was saved at
  `/private/tmp/cv-branch-cleanup-20261201.json`.
- Clean CPU core environment: **169 passed, 20 optional skips in 15.14 s**.
- CPU encoder + Hub environment: **311 passed, one optional Lightning skip in
  17.00 s**, with CUDA hidden and Hub offline. The existing multiprocessing
  DataLoader check ran outside the socket-restricted sandbox.
- All four lockfiles passed `uv lock --check --offline`; shell syntax and
  `git diff --check` passed. No new experiment or GPU run was launched.
- The six archive tags below were successfully pushed atomically to origin,
  preserving exact pre-cleanup heads before any branch deletion.

## Branch preservation and cleanup plan

Only branches whose exact heads are ancestors of updated main will be deleted
without an archive tag. Six other historical/duplicate branch heads will first
receive remote tags under `archive/2026-12-01/`, preserving their exact commits:

- `codex/import-project-proposal` — `cbb22d492533dcffc4e7be876f2c2c4b558510a6`
- `codex/pr2-agent-readiness` — `8817db51be46ac6985bc23aa68b9781a5cbe34f2`
- `codex/reopen-robotics-rollout-review` — `fe25cba7e2361d1456293e2f80df8fb805d89eaf`
- `codex/setup-uv-pytest-ci` — `653ffde5d506036d6cb1a05e4e5d42ff9ce5df70`
- `codex/synthetic-pilot-export` — `9123ee27b6913055c5befe2f1b846ad0ab6283ef`
- `codex/libero-nine-task-release` — `f6de45c168017419769f72892f6e3168073c0f6a`

An archived branch can be restored with `git switch -c <branch>
archive/2026-12-01/<branch>`, then pushed if needed. Archived historical work is
not silently added to main. Branch cleanup must recheck the recorded heads
before deletion and use explicit expected-head leases to avoid deleting a
branch another teammate updated in the meantime.

## Remaining limitations

CPU integration verification is separate from the recorded GPU experiments.
No new claim about model quality, feature generation, task 4 suitability or
experimental split design is made. The original `.DS_Store` modification and
ignored local credentials are preserved outside the PR.
