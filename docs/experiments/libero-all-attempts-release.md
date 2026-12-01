# LIBERO-10 release of all recorded attempts

## Scope and provenance

This release includes all 1,073 valid production rollouts from the
[initial collection](libero-1000-collection-attempt.md) and
[tasks 6 and 8 continuation](libero-unstarted-task-continuation.md).
It includes all 150 task 4 recordings and preserves their outcomes.
The six-video pilot is an independent qualification run. The original
quota-selected count remains 900 across nine tasks.

Packaging used commit `47aa5b224872b2341f7bac4a5fb394b994e403fc` on floodcity
with Python 3.12.9, Hugging Face Datasets 4.8.5, and PyAV 15.1.0. The original
rollouts used source `c20098365c4442075e2cc4c60b2b43890f037a40`, base seed
2026, at most 150 attempts per task, and up to 600 steps per attempt at 20 Hz.
The original collection plan's canonical digest is
`1e0bb08838e2aaf9e2dc14e9c0d51b3fc77308c6403c0f1320a0b61bf7277a30`.
Every row keeps its original receipt, seed, benchmark initial state,
per-step simulator outcomes and observed stop reason. Experimental splits
remain unassigned.

## Reproduce packaging and validation

```bash
uv sync --locked --extra hub
plan=configs/video/libero-collection.json
scope=configs/video/libero-release-all-attempts.json
uv run --locked --extra hub python -m cv_final_project.video.collection prepare \
  --plan "$plan" --release-scope "$scope" --collection "$COLLECTION" --output "$RELEASE"
uv run --locked --extra hub python -m cv_final_project.video.collection validate-hf \
  --plan "$plan" --release-scope "$scope" --output "$RELEASE"
```

Set `COLLECTION` to `~/cv_final_project/outputs/libero-1000.vvuSbu`
on floodcity. Use a fresh release path. The authorized publication scope
sets the public destination to `sunildkumar/libero-event-forecasting` and
is stored inside the sealed release. The publisher records the Hub commit
before readback, so rerunning with the same receipt can resume verification.

```bash
uv run --locked --extra hub python -m cv_final_project.video.publish_libero \
  --plan "$plan" --release-scope "$scope" --release "$RELEASE" \
  --receipt "$PUBLISH_RECEIPT"
```

## Validation results

| Measure | Result |
| --- | ---: |
| LIBERO-10 tasks | 10 |
| Native local VideoFolder rows | 1,073 |
| Simulator successes | 369 |
| Time limits without success | 704 |
| Task 4 rows | 150 |
| Task 4 successes | 19 |
| Interventions | 0 |
| Simulated duration | 23,118.7 s |
| Sealed publication package size | 496,627,959 bytes |
| Observed windows under the existing clip configuration | 24,110 |

All original episode IDs and receipt fields matched the local
all-attempts package. The audit fully decoded 20 representative videos
and checked their frame counts and timestamps. One success and one
timeout were decoded per task. All 1,073 episodes contribute windows.
The portable manifest and current clip config project 1,395 positive,
19,872 negative, and 2,843 censored three-second event labels. These are
counts from timestamps and simulator flags. Pretrained embeddings and
cache-bound label files are separate.

The package for publication is at
`~/cv_final_project/outputs/libero-publication.d6XzIT/release` on floodcity.
The episode manifest SHA-256 is
`eebf104253f4ed12f8c5c7bdfeee9123bce662ecc0080028db2e336c9032ef49`,
and the inventory SHA-256 is
`3fcaa7710bd9cc7463c30f2f0ec3bc641b5e367b678e9ec09d32d4904dada476`.
The scope digest is
`addbcfd8e7f7ab47a1c435f52e317a80dcc43aa459875454f2c619390fac9efd`.
The earlier local audit script and JSON are under
`~/cv_final_project/outputs/libero-all-attempts.tKsZdq`. The collection
stopping rules and repeated initial states affect observed rates.
No model fitting or W&B runs were part of packaging.

## Published readback

The detached floodcity run sealed, uploaded and verified the dataset in
310 s. Hugging Face confirmed that the repository is public, including
when queried anonymously. The publisher loaded all 1,073 rows at Hub
commit `f631bbda6c1bb940ee6b9a8572b84187d87a8f64` and compared episode IDs,
task IDs, outcomes, split assignments and checksum fields to the local
metadata. The sealed inventory SHA-256 matched. One success and one
timeout per task passed video and trajectory payload checksum checks
(20 videos and 20 trajectories). The verified receipt SHA-256 is
`bb40eaa1e8036ab7a8b3d1dfe8db22f0563441fea53be5126246d038d7a4d8bd`,
stored at `~/cv_final_project/outputs/libero-publication.d6XzIT/publish-receipt.json`.
[Immutable Hub revision](https://huggingface.co/datasets/sunildkumar/libero-event-forecasting/tree/f631bbda6c1bb940ee6b9a8572b84187d87a8f64)
