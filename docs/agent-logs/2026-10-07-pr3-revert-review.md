# 2026-10-07 — PR3 revert; Review

PR: [#4 — Continue robot rollouts and VLA forecasting study](https://github.com/sunildkumar/cv_final_project/pull/4) (draft replacement for merged PR #3).

## Work and tooling

The user reported that a colleague merged PR #3 before the work was finished
and explicitly requested reverting it and reopening the PR. Codex used Git and
GitHub's REST API to inspect the merge graph, preserve history, and restore a
reviewable branch. No subagents were used.

PR #3 merged commit `8817db51be46ac6985bc23aa68b9781a5cbe34f2` into
`codex/import-project-proposal` as merge commit
`8d518505bf45d80c028bac5655c858697e3e737a`. PR #2 and PR #1 were also already
merged, but their separate target branches did not contain PR #3's work. In
particular, `main` at `b20d8f59061116e57bf1bde1934925fce6917fd4` did not contain
that merge.

Created a normal first-parent revert, commit
`cbb22d492533dcffc4e7be876f2c2c4b558510a6`, and pushed it to
`codex/import-project-proposal`. No force push or history rewrite was used.
Verified the reverted tree exactly equals the merge's first-parent tree.

On the separate branch `codex/reopen-robotics-rollout-review`, reapplied the work
by reverting that revert, creating commit
`7a7e323dfb8912a392d9e28b560df32047c07c00`. This makes the original changes visible
in a new PR diff against the reverted base. Verified its tree exactly equals
PR #3's last head before adding this new per-PR log. The old PR's agent log is
preserved as historical evidence, rather than rewritten as the new PR's log.

The replacement will be a draft because the user explicitly said the work is
unfinished. The proposal branch remains the original review target; `main` is
not changed. Existing ignored weights, videos, environments, and the untracked
local `.DS_Store` are preserved. No policy training or new research experiment
was performed.

## Agent failures and corrections

A direct REST request to reopen PR #3 returned HTTP 422: “The pull request cannot
be reopened.” GitHub marks the PR merged and does not allow its state to change
back to open. The practical recovery is a replacement draft linked to #3, after
reverting the merged changes. This was a GitHub validation limitation, not an
automatic approval rejection. No implementation failure was observed during the
revert/reapply operations.

## Human diagnosis and implementation

The user identified the premature merge and authorized undoing it. No manual
code implementation or additional human review is recorded in this recovery.

## Verification and evidence

- `git diff --exit-code 8d518505bf45d80c028bac5655c858697e3e737a^1 cbb22d492533dcffc4e7be876f2c2c4b558510a6 --`
  passed: the revert restored the exact pre-merge contents.
- `git diff --exit-code 8817db51be46ac6985bc23aa68b9781a5cbe34f2 7a7e323dfb8912a392d9e28b560df32047c07c00 --`
  passed: reapplying the work restored the exact previous PR head contents.
- `UV_PROJECT_ENVIRONMENT=/private/tmp/cv-mac-video-ci-venv UV_OFFLINE=1
  make test PYTEST_ARGS="-q"` passed six tests in 0.16 seconds, without the
  optional simulator stack or network/model downloads.
- `UV_OFFLINE=1 uv lock --check` resolved 122 packages successfully;
  `git diff --check` passed.
- `git ls-remote` confirmed the proposal branch at `cbb22d4` and `main`
  unchanged at `b20d8f5`.
- Opened and attached replacement PR #4. GitHub confirmed `state=open`,
  `draft=true`, and the original proposal branch as the base. Its diff includes
  all eleven restored files plus this new agent log; no local media or
  `.DS_Store` was included. Remote CI remains pending at this log revision.

## Remaining limitations

The original merged PR #3 cannot literally be reopened; its discussion/history
remain there, with further work continuing in the replacement draft. Draft
status communicates that work is unfinished. The VLA collector, longer-task pilot, and forecasting experiments
remain unimplemented as described in the study notes.
