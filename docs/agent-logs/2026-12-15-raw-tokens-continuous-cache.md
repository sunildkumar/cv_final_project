# 2026-12-15 — Raw tokens; Continuous cache

PR: [#84](https://github.com/sunildkumar/cv_final_project/pull/84)

## Work and tooling

Codex coordinates the inventory, durable GPU queue, device checks and audits.
GPT-6.2 Sol agents implement the planner, extraction and memory-mapped loader
with CPU fixtures. Tools include Git, SSH, tmux, uv and pytest.

## Agent failures and corrections

The previous fixed-offset cache stored only means at future-only endpoints.
The proposed format retains raw rows for any supported future offset.
The original GPU study found numerical drift with changing batch cardinality.
The new writer pads partial forwards to four clips and discards padded rows.

An exact comparison of assessment tilt stopped the inventory at scene 5,
attempt 3. The discrepancy was about 7.1e-15 degrees. I added a regression
test and allowed 1e-10 degrees absolute error on tilt alone. All 3,650
development episodes then passed the inventory.

My first publisher assembled the index but tried to hash it before writing.
Unit tests had missed the publication path. I added atomic publication and
a test spanning receipts, publication, loading, pooling and overwrite refusal.
The rerun rehashed all payloads without re-encoding any video.

## Human diagnosis and implementation

Sunil requested fixed, supervision-independent features with pooling deferred
until training. He authorized the three servers and Millcreek.

Sunil reviewed three annotated examples and identified three consecutive misses,
a recovery and an unrecovered miss. I checked these against the 15 cm inventory.
The 10 cm overlay missed the last attempt. See the [review table](../experiments/bottle-continuous-cache.md#human-review).

## Verification and evidence

Initial read-only enumeration found 88,563 windows with 38,834 reusable rows.
The initial 22 focused tests passed. No test scenes enter the development plan.

The full CPU suite passed 539 tests with 9 skips. All ten GPU workers
finished and all 3,650 receipts passed the audit. See the
[cache report](../experiments/bottle-continuous-cache.md) for inputs and results.

## Remaining limitations

Raw and pooled verification passed. Sunil requested video review before fitting. No classification results are claimed.
