# 2026-12-08 — Moderate reset cache

## Work and tooling

The collection agent saves the raw reset RGB for moderate scenes. Codex
extended the existing Task 3 extractor and owns cache execution and checks.
The training agent consumes the manifests.

## Agent failures and corrections

Using each MP4 independently could introduce attempt-specific compression
variation into the reset control. The new collection preserves the raw image.
For the older corpus, every attempt uses the same decoded attempt-zero frame.
The manifest records which source was used.

## Human diagnosis and implementation

No human verification of the embeddings is recorded.

## Verification and evidence

Three CPU cache tests passed, including raw reset hash rejection and legacy
frame selection. The merge checks within-scene equality of pixel and feature
hashes. Live results will be recorded after extraction.
