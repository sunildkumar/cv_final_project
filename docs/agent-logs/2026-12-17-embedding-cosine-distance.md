# 2026-12-17 — Embedding cosine distance

## Work and tooling

The coordinator specified a development-only numerical diagnostic of the
selected spatial and global predictors. H1 authored the replay ticket and
source, used the existing PyTorch checkpoint loader and archived membership,
and evaluated the frozen model on Bumbershoot2 CPU.

## Agent failures and corrections

No execution failures were observed in this diagnostic.

## Human diagnosis and implementation

No separate human implementation or review is recorded.

## Verification and evidence

All 1,429 development validation rows had matching archived scene and target
keys. All six predictor MSE checks passed the existing tolerance and the
published means agreed to four decimal places. The arithmetic fixture for
parallel, orthogonal, antiparallel and zero-norm vectors passed. Exact input
hashes, code, settings, numerical outcomes and output paths appear in the
[experiment report](../experiments/bottle-paper-embedding-cosine.md).

## Remaining limitations

The cosine distances are descriptive on the reused development validation
set. No new fits or holdout evaluation occurred in this diagnostic, and no
paired scene uncertainty was estimated for the difference in cosine distance.
