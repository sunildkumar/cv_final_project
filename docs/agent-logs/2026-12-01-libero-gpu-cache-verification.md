# 2026-12-01 — LIBERO GPU preflight; Embedding cache verification

PR: [#38](https://github.com/sunildkumar/cv_final_project/pull/38)

## Work and tooling

Codex reviewed PR #36 in a local worktree, then created this stacked fix.
The launcher validates a single physical GPU UUID and checks CUDA visibility
in the encoder environment before staging or encoding. Grouped bundles bind
the SHA-256 of each embedding payload. The loader verifies the exact bytes
it decodes. Resume checks the train and validation payloads before reusing
completed fits, and held-out scoring checks test payloads after selections pass
verification.

## Agent failures and corrections

The original launcher allowed a comma-separated CUDA selection to reach the
encoder. Codex reproduced this with a stubbed uv command. The original grouped
bundle also accepted a valid-shaped test NPZ with altered embedding values.
The new checks reject both cases.

## Human diagnosis and implementation

Sunil requested the two fixes on a branch stacked on #36 and reserved Floodcity
for another agent. No human implementation or code review is recorded.

## Verification and evidence

- Locked offline CPU suite on macOS with CUDA hidden, `uv run --locked --extra
  encoder-cpu pytest -q`: 327 passed, five skipped.
- Shell tests use stubbed CUDA to verify invalid assignments fail before staging.
  The CPU gate/fit/test fixture verifies rejection of valid-shaped mutations to
  each split with the original cache manifests in place.
- Shell syntax and whitespace checks passed.

## Remaining limitations

Verification was local and CPU-only. Actual CUDA visibility on Floodcity and
the production encoder gate remain unverified. Older grouped bundles require
rebinding in a fresh directory. The existing encoder NPZ format is unchanged.
