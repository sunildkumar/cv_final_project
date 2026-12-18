# 2026-12-17 — Bottle holdout; Qwen

## Work and tooling

H3 adapted the original fixed BF16 Qwen runner to the shared ordered assessment
roster. H1 owned enrollment and feature extraction, and H2 owned integrated
scoring, freeze and release receipts. H1 reviewed H3's roster, decoding and
invalid-response policy. H3 reviewed H2's confusion metrics, paired comparisons,
warning thresholds and scoring path. The original five video checkpoints and
4B still-image control were retained. No fitting, threshold changes or paid
inference calls were made.

## Agent failures and corrections

- The first FC1/3 availability check found both occupied. Neither was touched
  when occupied. The owner subsequently authorized idle FC0 and FC2, both A100
  PCIe 80 GB devices.
- The first FC2 9B smoke passed. Its following two 2B starts and one 4B-image
  start failed CUDA driver initialization before an inference request. The
  worker visibility ordinal and physical UUID were unchanged, and the GPU
  reported no compute processes by NVML. The precise driver failure cause was
  unresolved. FC0 fallback qualification was launched under the unchanged
  settings without a reset. FC0 subsequently passed the 2B and 4B-image
  development smokes but failed the 9B backup smoke and all five initial
  assessment starts before any request. Each failed output was preserved. The
  owner approved an eight-minute cooldown before an identical 27B retry.
  FC0's retry and two subsequent FC2 27B training starts, including an
  eight-minute cooldown retry, still failed at the CUDA driver check. FC2
  nevertheless completed its separately qualified 9B assessment. The owner
  authorized the already-qualified BS2 GPU1 backup after H1's release.
- H3's first waiting tmux wrapper used a prefix session name that matched its
  own fallback session after the predecessor exited. H3's
  monitoring caught the delayed launch. H3 verified no active FC0 worker
  remained, terminated only the idle wrapper, switched to exact session
  matching, and started the fallback workers. No model result was affected.
- H1 identified that the first development adapter gate could admit IDs from
  the previously held-out range and accepted a merely safe episode identifier.
  H3 required validation membership in the digest-pinned development plan,
  exact scene/attempt identity and strictly ordered keys. Development replay
  then reverified identical ordered rows and RGB bytes.
- H3 identified integer output buffers in H2's initial confusion-ratio code
  and a missing Qwen video/still paired contrast. H2 corrected both and
  independently replayed its development classifiers.

## Human diagnosis and implementation

The owner authorized the assessment slate, released the fresh 150 scenes through
the coordinated freeze, and approved short BS2 backup qualification. No teammate
implementation or manual model-result review is recorded yet.

## Verification and evidence

- On CPU, `make test PYTEST_ARGS='-q tests/test_bottle_qwen.py'` passed 8 tests.
  The full suite `make test PYTEST_ARGS='-q'` passed 363 tests with 74 skips.
- The development adapter reproduced all 1,429 ordered matched validation
  windows and all 150 complete decoded RGB array SHA-256 hashes against the
  archived Qwen manifest. The hardened development manifest SHA-256 is
  `94c2bf95a08a2885304a4f9d8a2122c964f1221887020caff18ea1e4bac5d034`.
- Inference/worker source `1ac6f53d7f1730924d7559c577a9ad2e51c9dab6` and
  hardened adapter/auditor `6130808a3a1481f3a2c2c13a59ecbac81ae9546b`, with
  unchanged runner bytes between sources. The base plan and the development-only
  supplemental profile are stored under
  `/millcreek/home/sunil/cv-bottle-holdout-qwen-20261217/`.
- After the coordinated release, the adapter verified the shared H1 roster and
  materialized 750 full RGB files for 7,201 ordered matched windows across all
  150 fresh scenes. The manifest SHA-256 is
  `45c0111f98d30f3b70608e1a68d753b47b1b3c51c30a79b46ccf5beff05df4a1`.

The completed FC2 9B ledger passed the independent per-arm audit, with
7,201 valid requests, no errors and 39.529% macro-F1. Audit
SHA-256 `3d49ef48346a4793f8a5d0cb23751695c1fe9221834422cf25f79437e54e500d`.
BS2 backup training fixtures match the archived A100 and current FC0 results
exactly on all three 2B video and all three 4B image requests, including
predictions, token IDs and decoded media hashes. Receipt SHA-256
`debd4278efe6f9ab95c276030a8b466ea6b20f1e35575a1c9a31e874869c3d6c`.

## Remaining limitations

Five assessment arms completed with 7,201 valid responses each and zero
invalid/timeout responses. H2 independently audited all five after H3 was
interrupted and the coordinator transferred the final reporting task.
All completed arms share exact roster, video/latest-frame hashes and
original prompt/token/model provenance. The final cross-audit SHA-256
is `bddb68c7ceeeefa81ee4f64f89f31c8162a632735e91a92da5d7c86a0f02c0a4`.
The reporting-only paired summary is
`8f4aa2a8b5307d424dd6b57153a570c6da3a9aacc3d4a1c2e2a3e9e2d3663590`.
The [Qwen report](../experiments/bottle-holdout-qwen.md) gives the completed
scores, ledger hashes, coverage, runtime and W&B evidence.

The fixed 27B video arm remains unavailable because persistent driver
initialization failures precluded a qualified fresh run. The owner held
that arm after failed retries. No response rows or score are invented.
