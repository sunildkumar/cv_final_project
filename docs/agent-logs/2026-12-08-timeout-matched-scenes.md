# 2026-12-08 — Timeout matched scenes

## Work and tooling

Codex coordinated six leased GPU workers with the training agent, who owns
the frozen plan, validation audit and release of held-out evaluation.
This PR adds a separate read-only analysis of the resulting nine predictions.
NumPy computes scene-paired contrasts. Matplotlib plots all twelve cutoffs.

## Agent failures and corrections

The initial analysis draft expected saved aggregate metrics for every frame.
The training implementation saves them only at the five prespecified frames.
The script now cross-checks those five and computes all twelve from raw scores.

## Human diagnosis and implementation

Sunil proposed propagated memory and the single-frame baseline. No human code
review of this analysis is recorded.

## Verification and evidence

A CPU fixture checks ties, unequal pair counts, single-outcome exclusion and
identical-model bootstrap differences. A synthetic end-to-end fixture exercised
score alignment, AP checks and both plot renders. These fixture values are
excluded from scientific results.

## Remaining limitations

The matched comparison conditions on seeing both outcomes in a scene. It
cannot identify causal effects of actions or memory. Scene bootstrap intervals
condition on one training seed and the selected checkpoints.
