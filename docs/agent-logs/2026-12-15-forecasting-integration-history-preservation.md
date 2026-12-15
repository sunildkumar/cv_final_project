# 2026-12-15 — Forecasting integration; History preservation

PR: [#81](https://github.com/sunildkumar/cv_final_project/pull/81)

## Work and tooling

Sunil requested cleanup with all findings retained. Codex used Git, GitHub,
and uv to combine the grouped LIBERO, Task 3, placement pilot, bottle and
planning branches on top of main at d687b9b. Merge commits retain the original
authors and earlier versions of updated reports. The separate interim
OpenRouter evaluation (#37) stays open.

## Agent failures and corrections

The initial SSH fetch failed. Authenticated HTTPS worked. The encoder branches
had incompatible edits, so the shared token iterator now feeds both raw and
pooled encoding. Two branches independently created tests/test_bottle_scale.py.
Kept the forecast tests there and preserved the rollout tests byte for byte
in tests/test_bottle_scale_collection.py.

## Human diagnosis and implementation

Sunil asked to retain negative results. No additional human code review or
manual rerun is recorded here.

## Verification and evidence

- Verified all 43 source tips as ancestors with git merge-base and compared
  source trees against the integrated tree. All 518 distinct paths are present.
- Local CPU suite via `make test PYTEST_ARGS='-q --tb=short'` passed 477 tests
  with 9 skips. The first sandboxed invocation could not read the uv cache.
- `git diff --check origin/main` passed. No experiments were rerun.

## Remaining limitations

This integrates the recorded work at its existing level of completion.
[Fine-tuning](../experiments/bottle-finetune.md) and the
[oracle diagnostics](../experiments/bottle-forecast-diagnostics.md) include
negative findings. The [scaling plan](../experiments/bottle-scaling.md)
and [CVAE report](../experiments/bottle-scale-cvae.md) distinguish planned
assessment from measured results. External datasets, weights and run artifacts
are outside this Git history audit.

## Source revisions

Each link points to the exact source tree before integration.

| PR | Branch | Revision |
| --- | --- | --- |
| [#36](https://github.com/sunildkumar/cv_final_project/pull/36) | codex/libero-grouped-forecasting | [6c9447f23d](https://github.com/sunildkumar/cv_final_project/tree/6c9447f23da76f966614d303ce6e54fdd31f7f66) |
| [#38](https://github.com/sunildkumar/cv_final_project/pull/38) | codex/libero-cache-gpu-verification | [98e2095134](https://github.com/sunildkumar/cv_final_project/tree/98e2095134915e2338b78c108f92eec6440be6fb) |
| [#39](https://github.com/sunildkumar/cv_final_project/pull/39) | codex/libero-distributed | [c07cda8fcf](https://github.com/sunildkumar/cv_final_project/tree/c07cda8fcf7f52caecb3f1bc74b4cb000eee7d84) |
| [#40](https://github.com/sunildkumar/cv_final_project/pull/40) | codex/libero-capacity | [a5d2945a63](https://github.com/sunildkumar/cv_final_project/tree/a5d2945a639b37ee7374a29d9a05dfdb02d438ee) |
| [#41](https://github.com/sunildkumar/cv_final_project/pull/41) | codex/libero-campaign-evidence | [bddc2044d0](https://github.com/sunildkumar/cv_final_project/tree/bddc2044d098285a41f22ed1ca40caf97b130437) |
| [#42](https://github.com/sunildkumar/cv_final_project/pull/42) | codex/task3-streaming-models | [491425178d](https://github.com/sunildkumar/cv_final_project/tree/491425178df67bbb9124653721bc30736fd969f3) |
| [#43](https://github.com/sunildkumar/cv_final_project/pull/43) | codex/task3-stream-training | [7db21f600c](https://github.com/sunildkumar/cv_final_project/tree/7db21f600c7fa6527429f3dbb911aa9f4e79817f) |
| [#44](https://github.com/sunildkumar/cv_final_project/pull/44) | codex/task3-scenes-noise | [805154c57b](https://github.com/sunildkumar/cv_final_project/tree/805154c57bbf16f3d560c9cbd36cd6b624340ccc) |
| [#45](https://github.com/sunildkumar/cv_final_project/pull/45) | codex/task3-clip-cache | [8f4cd54eab](https://github.com/sunildkumar/cv_final_project/tree/8f4cd54eab239e40c196ff0d383545523c312885) |
| [#46](https://github.com/sunildkumar/cv_final_project/pull/46) | codex/task3-timeout | [2c91f1b491](https://github.com/sunildkumar/cv_final_project/tree/2c91f1b4915ae2ca989d0554b111cf6729a03044) |
| [#47](https://github.com/sunildkumar/cv_final_project/pull/47) | codex/task3-timeout-analysis | [b1cdc6bfbb](https://github.com/sunildkumar/cv_final_project/tree/b1cdc6bfbbae06a2ca60c30ceb961c39a843a6c3) |
| [#48](https://github.com/sunildkumar/cv_final_project/pull/48) | codex/task3-monitor | [1d5ad24a4b](https://github.com/sunildkumar/cv_final_project/tree/1d5ad24a4b042f4268ea21c6dbbaf0680e4746be) |
| [#49](https://github.com/sunildkumar/cv_final_project/pull/49) | codex/task3-gemini | [02f49d620b](https://github.com/sunildkumar/cv_final_project/tree/02f49d620bb4ae5e6486669fe134b394dc6c10ad) |
| [#50](https://github.com/sunildkumar/cv_final_project/pull/50) | codex/task3-monitor-analysis | [31dd7241bf](https://github.com/sunildkumar/cv_final_project/tree/31dd7241bf4962ffec7e69d2960a01dd020e2a6d) |
| [#52](https://github.com/sunildkumar/cv_final_project/pull/52) | codex/task3-diversity | [9dfbb716eb](https://github.com/sunildkumar/cv_final_project/tree/9dfbb716eb0c9e8c3bb00f9802eefd815da105b5) |
| [#53](https://github.com/sunildkumar/cv_final_project/pull/53) | codex/moderate-monitor | [4c8a831150](https://github.com/sunildkumar/cv_final_project/tree/4c8a8311500a9630de3bdb5ad41184f6f14e4c9c) |
| [#54](https://github.com/sunildkumar/cv_final_project/pull/54) | codex/moderate-cache | [52ced240ab](https://github.com/sunildkumar/cv_final_project/tree/52ced240ab1508e1a250bdd860e32df0186b47bd) |
| [#55](https://github.com/sunildkumar/cv_final_project/pull/55) | codex/task3-moderate | [98f0a0ff71](https://github.com/sunildkumar/cv_final_project/tree/98f0a0ff719a4173929bb6d896125f587a9b39c1) |
| [#56](https://github.com/sunildkumar/cv_final_project/pull/56) | codex/moderate-matched | [0ae175236c](https://github.com/sunildkumar/cv_final_project/tree/0ae175236c29177f15a67593c50206b03e53972d) |
| [#57](https://github.com/sunildkumar/cv_final_project/pull/57) | codex/task3-horizons | [dc2a75398c](https://github.com/sunildkumar/cv_final_project/tree/dc2a75398cb3eb1ecddf10757ff0803c84518f06) |
| [#58](https://github.com/sunildkumar/cv_final_project/pull/58) | codex/horizon-audit | [c9edd4ddf6](https://github.com/sunildkumar/cv_final_project/tree/c9edd4ddf63e822167c04b6b763bd3863d3a1d85) |
| [#59](https://github.com/sunildkumar/cv_final_project/pull/59) | codex/horizon-curves | [6262c9b424](https://github.com/sunildkumar/cv_final_project/tree/6262c9b424d3c3d364c20df8469b37af638fab94) |
| [#60](https://github.com/sunildkumar/cv_final_project/pull/60) | codex/task3-replay | [eff6d3c0d8](https://github.com/sunildkumar/cv_final_project/tree/eff6d3c0d8ce89238b53904e1a59c5f46eb79f19) |
| [#61](https://github.com/sunildkumar/cv_final_project/pull/61) | codex/moderate-tokens | [d93ecc6b74](https://github.com/sunildkumar/cv_final_project/tree/d93ecc6b747dc5a4676df2679ad64343117bb88e) |
| [#62](https://github.com/sunildkumar/cv_final_project/pull/62) | codex/task3-raw-training | [db00c86620](https://github.com/sunildkumar/cv_final_project/tree/db00c8662051688134e7160f54e76ae45f81a7ca) |
| [#63](https://github.com/sunildkumar/cv_final_project/pull/63) | codex/raw-diagnostics | [468f4371ba](https://github.com/sunildkumar/cv_final_project/tree/468f4371ba9fa521162545101ec9494dfe5395bb) |
| [#64](https://github.com/sunildkumar/cv_final_project/pull/64) | codex/raw-followups | [7da4177416](https://github.com/sunildkumar/cv_final_project/tree/7da4177416ad8395a3e070657bec5b4e5a6c9230) |
| [#65](https://github.com/sunildkumar/cv_final_project/pull/65) | codex/moderate-learning | [7de216be92](https://github.com/sunildkumar/cv_final_project/tree/7de216be928ff29ba1733bad2e600a8a8b2d1748) |
| [#66](https://github.com/sunildkumar/cv_final_project/pull/66) | codex/warning-curves | [8c27a5dbea](https://github.com/sunildkumar/cv_final_project/tree/8c27a5dbea951eb01b489d66dca632c8fdaaeb0f) |
| [#67](https://github.com/sunildkumar/cv_final_project/pull/67) | codex/embedding-audit | [355a8f0b9a](https://github.com/sunildkumar/cv_final_project/tree/355a8f0b9a4401fd7a6e2e9d8f7b4167faf1eaf1) |
| [#68](https://github.com/sunildkumar/cv_final_project/pull/68) | codex/state-probes | [54968602f1](https://github.com/sunildkumar/cv_final_project/tree/54968602f14324fc959b6cba1b840d520e88df71) |
| [#69](https://github.com/sunildkumar/cv_final_project/pull/69) | codex/physical-pair | [a11d8ca8cb](https://github.com/sunildkumar/cv_final_project/tree/a11d8ca8cb9f89528978014fbe6e10cf8097f036) |
| [#70](https://github.com/sunildkumar/cv_final_project/pull/70) | codex/three-pilot | [d566299e06](https://github.com/sunildkumar/cv_final_project/tree/d566299e06fd338bae0a532293e8cea6c59e79eb) |
| [#71](https://github.com/sunildkumar/cv_final_project/pull/71) | codex/pilot-events | [bace406674](https://github.com/sunildkumar/cv_final_project/tree/bace406674ab85cc97d0288a7525e2f8915a0048) |
| [#72](https://github.com/sunildkumar/cv_final_project/pull/72) | codex/bottle-data | [c82dfdf4df](https://github.com/sunildkumar/cv_final_project/tree/c82dfdf4dfaa0bc35874c57f465d59d8c1841dab) |
| [#73](https://github.com/sunildkumar/cv_final_project/pull/73) | codex/bottle-oracle | [32ef7289c4](https://github.com/sunildkumar/cv_final_project/tree/32ef7289c4e163f9cf39c723acc7a31909a33641) |
| [#74](https://github.com/sunildkumar/cv_final_project/pull/74) | codex/bottle-dynamics | [d2596b31e5](https://github.com/sunildkumar/cv_final_project/tree/d2596b31e593976d2091d0b0d2f0ff6ef1945501) |
| [#75](https://github.com/sunildkumar/cv_final_project/pull/75) | codex/bottle-direct | [6a60dd5978](https://github.com/sunildkumar/cv_final_project/tree/6a60dd597801a3ad2a8c9fdcfacee6debbb8e528) |
| [#76](https://github.com/sunildkumar/cv_final_project/pull/76) | codex/bottle-finetune | [19a0489d78](https://github.com/sunildkumar/cv_final_project/tree/19a0489d78673f2ad7ccde6b867797efd93e2c90) |
| [#77](https://github.com/sunildkumar/cv_final_project/pull/77) | codex/bottle-diagnostics | [1dadbc0f43](https://github.com/sunildkumar/cv_final_project/tree/1dadbc0f433672c8bd78cb0fbaa6f9e0b1834782) |
| [#78](https://github.com/sunildkumar/cv_final_project/pull/78) | codex/bottle-scale | [8f0491e534](https://github.com/sunildkumar/cv_final_project/tree/8f0491e534577453ddd136ef7881cbe468b589f0) |
| [#79](https://github.com/sunildkumar/cv_final_project/pull/79) | codex/bottle-scale-data | [7a79b793c7](https://github.com/sunildkumar/cv_final_project/tree/7a79b793c763bc4eed8d6c8b165ea53acc91d079) |
| [#80](https://github.com/sunildkumar/cv_final_project/pull/80) | codex/bottle-forecasting-backlog | [f71368ca0a](https://github.com/sunildkumar/cv_final_project/tree/f71368ca0a149ba9c99a9fd06c09db61eca89cfa) |
