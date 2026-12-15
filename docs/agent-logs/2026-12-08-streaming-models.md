# 2026-12-08 — Streaming models

PR [#42](https://github.com/sunildkumar/cv_final_project/pull/42)

## Work and tooling

Codex implemented a batch-first PyTorch API for four backbone choices and an
optional residual forecast head. Callers own episode boundaries and state.
The vanilla RNN uses tanh. The Transformer learns its initial memory and attends
jointly to the current clip and prior slots. Each backbone shares its features
between a linear classifier and an optional two-layer residual MLP.

## Agent failures and corrections

Local SSH authentication failed. GitHub CLI credentials over HTTPS worked
for remote branch lookup. No model test failures observed.

## Human diagnosis and implementation

The user identified the two-clip reset limitation and proposed propagating
Transformer tokens. No human code review recorded yet.

## Verification and evidence

On macOS CPU, make test-encoder PYTEST_ARGS=-q passed 348 tests with 5 skipped.
The 13 focused tests cover sequence/step agreement, reset, history gradients,
auxiliary gradients, persistence, invalid input and classification alone.

## Remaining limitations

These checks use small deterministic tensors. GPU training, model quality,
padding masks and real trajectory assembly belong to downstream integration.
