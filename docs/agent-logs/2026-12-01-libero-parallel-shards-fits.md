# 2026-12-01 — LIBERO parallel shards; Independent fits

PR: [#39](https://github.com/sunildkumar/cv_final_project/pull/39)

## Work and tooling

A Codex implementation subagent used a local worktree stacked on PR #38.
The parent agent coordinated GPU access and a separate agent handled launch
qualification. This PR partitions a source-verified stage into whole-rollout
shards, binds the completed caches, runs one fit per model and budget, and
assembles the sealed comparison. The frozen LIBERO protocol and CUDA
dependency locks were reused.

## Agent failures and corrections

The first implementation compared portable source metadata but allowed episode
receipts from a different staged manifest. Before submission the parent review
flagged this. The worker and assembler now require the exact canonical staged
manifest hash. Binding also rejects changes to a copied cache between assembly
and signing, rather than replacing the producer checksum.

## Human diagnosis and implementation

Sunil requested parallel execution and specified the GPU allocation. No
human code implementation or review of this PR is recorded.

## Verification and evidence

- Focused offline CPU tests passed. They exercise whole-episode assignment,
  checksum-verified replay without re-encoding, split coverage, source-identity
  rejection, and mutation rejection between assembly and binding.
- The CPU fixture moves the fit bundle to a different directory, runs all 12
  fits before restoring the test cache, and seals and evaluates their
  checkpoints after the full bundle is available.
- The locked offline CPU suite passed with 329 passed and 5 skipped. CUDA
  was hidden. The production gate and real GPU results are separate checks.

## Remaining limitations

The full GPU embedding build, fit campaign, and held-out scores are outside the
evidence in this PR. The direct CUDA entry points have not been run locally.
Use a shared canonical stage or preserve the same staged manifest bytes when
transferring caches to the coordinator.
