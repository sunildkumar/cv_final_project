# 2026-12-08 — Gemini onset; review

[PR 49](https://github.com/sunildkumar/cv_final_project/pull/49)

## Work and tooling

The parent agent coordinated the research and supplied the first 57 Gemini
responses, original prompt and browser reviewer. The data agent used Python,
OpenRouter, SSH and Git to expand the queue, preserve episode IDs, validate
split membership, package model labels, and implement review reconciliation.
Other agents own monitor training and independent evaluation.

## Agent failures and corrections

I initially assumed an upload visible on Floodcity would be immediately
visible on Bumbershoot. Both training agents reported the missing smoke file.
I mirrored directly to Bumbershoot and checked the row count there. The first
campaign stopped at the key budget after 57 responses. I retained those
results and resumed only unattempted videos after the key changed.

## Human diagnosis and implementation

Sunil requested review of unresolved responses and provided account access.
No human labels or code review are claimed in this model-only report.

## Verification and evidence

Local CPU `make test PYTEST_ARGS="-q"` passed 190 tests with 26 skipped.
The data agent compared the checked-in prompt to the original launcher,
verified every source video hash and stream geometry, and checked historical
result reuse. See the [annotation report](../experiments/task3-gemini-onset.md).

## Remaining limitations

A simulator timeout gives no independent ground-truth onset frame. The
reviewer records assisted judgments. No browser automation was used.

## Final export audit

The first export treated two success responses with null evidence as invalid.
Comparison against all provider JSON caught that discrepancy before handoff.
I preserved the original outcome and null evidence, added a regression test,
and verified every final model field against raw responses. The 326-row
model-only export matched by SHA-256 on Floodcity and both Bumbershoot hosts.
Node checked the review JavaScript syntax. The UI has no automated browser
verification in this pass.
