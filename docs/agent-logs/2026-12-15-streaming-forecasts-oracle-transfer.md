# 2026-12-15 — Streaming forecasts; Oracle transfer

## Work and tooling

Codex coordinated three Sol agents (predictors, forecastfit and transfer),
integrated their modules and ran the comparison via Git, SSH, tmux, uv and W&B.

## Agent failures and corrections

The default uv cache was inaccessible during a focused sandbox run. Using a
writable cache and the existing locked encoder environment resolved it.

## Human diagnosis and implementation

Sunil approved the four comparisons following the streaming oracle pilot.
No human implementation in this PR.

## Verification and evidence

[Protocol and results](../experiments/bottle-stream-forecasts.md). All five runs completed and synced. The locked CPU suite passed 564
tests with 9 skips. Each run replayed the frozen teacher decisions exactly.
The plotting CLI independently matched every confusion matrix and selection
from saved predictions and epoch logs. Codex inspected both rendered charts.
An automated approval timed out while reading results. The retry succeeded.

## Remaining limitations

Single seed and development scenes only.
