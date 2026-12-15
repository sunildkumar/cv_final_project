# 2026-12-15 — Raw tokens; Continuous cache

PR: pending

## Work and tooling

Codex coordinates the inventory, durable GPU queue, device checks and audits.
GPT-6.2 Sol agents implement the planner, extraction and memory-mapped loader
with CPU fixtures. Tools include Git, SSH, tmux, uv and pytest.

## Agent failures and corrections

The previous fixed-offset cache stored only means at future-only endpoints.
The proposed format retains raw rows for any supported future offset.
The original GPU study found numerical drift with changing batch cardinality.
The new writer pads partial forwards to four clips and discards padded rows.

## Human diagnosis and implementation

Sunil requested fixed, supervision-independent features with pooling deferred
until training. He authorized the three servers and Millcreek.

## Verification and evidence

Initial read-only enumeration found 88,563 windows with 38,834 reusable rows.
The initial 22 focused tests passed. No test scenes enter the development plan.

## Remaining limitations

Production verification is pending. No classification results are claimed.
