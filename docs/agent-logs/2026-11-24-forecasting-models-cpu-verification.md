# 2026-11-24 — Forecasting models; CPU verification

PR: [#8](https://github.com/sunildkumar/cv_final_project/pull/8).

## Work and tooling

The lead Codex agent used the project-local research orchestration workflow to
coordinate model implementation and review. The modeling branch starts from
commit `fc8ee8c` on [PR #6](https://github.com/sunildkumar/cv_final_project/pull/6)
for its cache contract and optional CPU PyTorch environment.

- `architecture_tickets` checked the proposal and cache interface, then wrote
  the four implementation tickets and usage notes.
- `clip_mlp` implemented the current-clip MLP and its CPU checks.
- `gru_models` implemented the causal GRU and auxiliary GRU and their tests.
- `causal_transformer` implemented the separate causal transformer and its tests.
- The lead reviewed the interfaces and implementations, ran the integrated
  verification, and prepared the draft PR.

## Agent failures and corrections

No implementation failure was observed. A proposed follow-up package audit was
not dispatched because the collaboration tool reported a thread limit. The
lead verified model imports through the documented usage example instead.

## Human diagnosis and implementation

Sunil specified the frozen encoder, model scope, constructor configurability and
verification-only deliverables. Aditya leads the data work. No human review or
implementation for this modeling change is recorded yet.

## Verification and evidence

- The ticket draft passed a whitespace check.
- The `clip_mlp` agent reported 11 passing focused CPU tests for M1.
- The `gru_models` agent reported 16 passing focused CPU tests for M2 and M3.
- The `causal_transformer` agent reported 12 passing focused CPU tests for M4.
- `make test PYTEST_ARGS=-q` in a separate core environment reported 69 passed
  and 6 skipped where optional dependencies were absent.
- `make test-encoder PYTEST_ARGS=-q` reported 116 passed with CUDA hidden.
- The documented Python example ran on CPU and produced the expected four
  event logit shapes and the `[2, 2, 1024]` auxiliary prediction shape.

## Remaining limitations

The tests use synthetic input embeddings. No encoder execution, GPU jobs,
training runs, ablation experiments or model quality results are part of this
change. The dataset, target event and forecasting horizons remain open.
