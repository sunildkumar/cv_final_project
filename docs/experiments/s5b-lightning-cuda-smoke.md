# S5b Lightning CUDA smoke test

## Method

Fit the future-embedding GRU for one optimizer step on the encoder qualification
fixture. Use one example each for train, validation, and test. Select the
checkpoint by validation mean Euclidean XY error and call the separate test
command with the fit report. This checks the Lightning, CUDA, cached embeddings,
and offline W&B integration on a bounded fixture.

- Source revision `f016d89e063ffbb2ad1ece336fe0de40e5bd5474`.
- Floodcity physical GPU 0, NVIDIA A100 80 GB PCIe, exposed as `cuda:0`.
  The host-local lease was held through fit and test and was available after
  exit. The device reported 4 MiB and 0% utilization after release.
- uv 0.11.17 and Python 3.12.9 with the locked `training` project and `cu128`
  extra. Torch 2.11.0+cu128, Lightning 2.6.6, and W&B 0.31.2.
- Source SHA-256 `88b521bfbe13905464bfcfbce2125c5ec1b193cf5756899875492b0b69fc81d0`.
  Cache SHA-256 `fa93eaeec5e8c941510c88e2773d0542e4dc21114aaefcd0fa131989b23c892d`.

## Reproduce

Use the pinned checkout and prepared `training` cu128 environment. Acquire
the host-local lease for the approved physical GPU and expose its UUID via
`CUDA_VISIBLE_DEVICES`. Set `FIXTURE` to the root of the
`encoder-cu128-qualification.DmAzIx` fixture on floodcity, and set `OUT` to
a new output root. Verify the fixture manifest hashes above.

```bash
common=(--source-manifest "$FIXTURE/videos/manifest.json"
  --cache-manifest "$FIXTURE/embeddings/manifest.json"
  --device cuda:0 --tracking offline --variant qualification-smoke)
run=(uv run --project training --locked --no-sync --extra cu128
  python -m cv_final_project.synthetic_train)
"${run[@]}" fit "${common[@]}" --output "$OUT/fit" \
  --model future_embedding_gru --seed 1701 --epochs 1 \
  --learning-rate 0.001 --batch-size 1 --aux-weight 0.1
"${run[@]}" test "${common[@]}" --fit-report "$OUT/fit/report.json" \
  --output "$OUT/test"
```

## Results

| Phase | Outcome | Verified artifacts | Runner time |
| --- | --- | --- | ---: |
| Fit | Passed, one optimizer step | Train and validation CSV metrics, offline W&B record, selected checkpoint and SHA-256 | 2.34 s |
| Test | Passed, one test example | Test CSV metrics, offline W&B record, one ordered prediction | 1.61 s |

All splits recorded total loss, normalized XY MSE, mean Euclidean XY error in
pixels, sample count, future embedding MSE, and valid future-target count.
The selected checkpoint SHA-256 was
`1b2047ed41302e2e4531627d972b5cce0adb9b2b8eb2c970362425f53399a38d`.
The run artifacts are under
`~/cv_final_project/outputs/s5-lightning-cuda-smoke.o5BMjM` on floodcity.
The smoke fixture is separate from the pilot dataset. The full S5 comparison
and online W&B upload are pending.
