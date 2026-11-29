# S5a grouped V-JEPA throughput

## Method

Use the pinned V-JEPA 2 ViT-L FPC64 checkpoint and the original source manifest
with SHA-256 `7fb34d4b53e60fabf6e64be90237b938040b964ce02c77656b835d54bf736ccb`.
Benchmark on floodcity physical GPU 2, an NVIDIA A100 80 GB PCIe, while the
original batch-1 encoder remains active on GPU 0. Time the same 25 observed and
future video pairs for each profile after a separate warm-up. Include source
hashing, decoding, checkpoint preprocessing, encoding, and NPZ compression and
writing in the timed period. Each trajectory contributes two observed clips
and one auxiliary future clip.

Compare saved embeddings against both the original GPU 0 batch-1 archives and
the new GPU 2 batch-1 archives. Require exact identity and timing metadata,
finite float32 arrays, element-wise agreement at `rtol=1e-5` and
`atol=2e-5`, maximum absolute difference at most `1e-4`, and per-clip cosine
similarity at least `0.999999`.

## Reproduce

Use benchmark commit `4911803bb2b2712e5b7a5dd996800de36945e865`,
the locked encoder cu128 environment, uv 0.11.17, and the already cached
checkpoint. Use a fresh output and point `LEGACY_ARCHIVES` to the original
GPU 0 cache's `embeddings` directory.

```bash
encoder-cu128/cache_parallel_worker.sh benchmark 2 "$GPU2_UUID" \
  "$BENCHMARK_COMMIT" "$SOURCE_SHA256" 1200 "$SOURCE_MANIFEST" \
  "$BENCHMARK_OUTPUT" --reference-npz-dir "$LEGACY_ARCHIVES" \
  --count 25 --batches 1 2 4 8
```

The full report is in
`~/cv_final_project/outputs/s5a-gpu2-batches.WitydB/benchmark/benchmark.json`
on floodcity. Its SHA-256 is
`c9a50f58e47452b92af2edc215259792f7bb33b46beb75c0e57b4f9e3e1f1ef7`.
For the parallel continuation, use producer commit
`2fe2a66671270a805bc71bcb675bfd44f62bdbda` and the exact
`resume-plan.json` under `~/cv_final_project/outputs/s5a-parallel-cache.tZTdk0`.

```bash
encoder-cu128/resume_parallel_pilot.sh "$RESUME_PLAN" "$RESUME_PLAN_SHA256"
```

## Results

| Clip batch | Time for 25 trajectories (s) | Trajectories/s | Peak CUDA reserved (GiB) | Parity |
| ---: | ---: | ---: | ---: | :--- |
| 1 | 58.21 | 0.429 | 1.95 | Passed |
| 2 | 55.30 | 0.452 | 2.65 | Passed |
| 4 | 55.67 | 0.449 | 4.09 | Passed |
| 8 | 55.37 | 0.451 | 6.93 | Passed |

Batch 2 was the fastest measured profile and improved throughput by 5.3% over
batch 1. The difference between batches 2 and 8 was under one tenth of a second
for the whole timed subset. Batch 2 used less than half the reserved memory of
batch 8. The largest change against the original GPU 0 archives was
`3.82e-6` for every tested batch above 1. This single timing sweep did not
measure batches above 8 or establish the timings' repeatability.

CPU recovery verified and copied all 1,293 original archives byte for byte.
GPU 0 passed a separate nine-trajectory parity check. Its first shard admission
encountered residual GPU activity soon after the smoke run. After the device
settled, the retry started at source index 1,293 while GPU 2 continued at
index 5,647. Both shards are writing archives with clip batch size 2.
The merge is queued to validate exact source coverage and cross-split checks
before publishing one cache.
