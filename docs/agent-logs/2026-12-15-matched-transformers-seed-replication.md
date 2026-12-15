# 2026-12-15 — Matched Transformers; Seed replication

## Work and tooling

Codex coordinated the comparison and owns integration, protocol, remote
execution and review. Three Sol agents handled the direct model (directmatch),
seed plumbing (seedfit) and paired analysis (repstats). Git, SSH, tmux, uv
and W&B support the run.

## Agent failures and corrections

The earlier grid MLP control left architecture as a possible explanation for
the gain. This follow-up matches the Transformer, residual path and classifier.

## Human diagnosis and implementation

Sunil accepted the matched comparison and seed replication. No manual labels
changed for this experiment.

## Verification and evidence

[Report](../experiments/bottle-matched-transformers.md). All nine runs finished on Floodcity. The full locked CPU suite passed
574 tests with 9 skips. Focused tests compared initialization and verified
Transformer and classifier updates beyond weight decay. The default uv cache
was inaccessible to a sandboxed worker, which used a writable temporary cache.
Recomputed metrics from saved labels and predictions for all nine runs,
checked identical validation membership, source, and epoch selections, and
visually inspected the paired score and loss plots. Seed 2026 reproduced
all original MLP and forecast classifications.

## Remaining limitations

Single task and horizon. Fixed development sample, no test access.
