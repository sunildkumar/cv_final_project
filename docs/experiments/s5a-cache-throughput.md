# S5a V-JEPA cache throughput

## Method

Generate the constant-acceleration pilot at merged revision
`27c099b41b6bb51166df0143f8ba5f86c338533a`, with seed 2026 and
`configs/motion-acceleration-pilot.json`. The source export contains 5,000
train, 2,500 validation, and 2,500 test trajectories, each with a separate
observed and future video. Before timing, verify the config and exact split
counts, check both file paths for every trajectory, and decode one pair from
each split to check cadence, dimensions, content hashes, and clip coverage.
The source manifest SHA-256 is
`7fb34d4b53e60fabf6e64be90237b938040b964ce02c77656b835d54bf736ccb`.

Use the pinned V-JEPA 2 ViT-L FPC64 encoder
`facebook/vjepa2-vitl-fpc64-256` at revision
`b3c1679b7c34d3255ef3547f27c7b226aefab26f` with batch size one clip on
floodcity physical GPU 0, an A100 80 GB PCIe. Each trajectory encodes two
observed clips and one auxiliary target clip. Warm up on the first training
trajectory. Time the next 24 training trajectories through file hashing,
video decoding, encoding, and compressed NPZ writing. Exclude model load,
warm-up, initial manifest parsing, and final manifest publication from the
record-level estimate.

## Reproduce

Generate the source dataset from its pinned revision with CUDA hidden.

```bash
CUDA_VISIBLE_DEVICES='' uv run --project encoder-cu128 --locked --no-sync \
  python -m cv_final_project.generate_motion --format paired-video \
  --config configs/motion-acceleration-pilot.json --output "$VIDEO_ROOT"
```

From the benchmark checkout at
`f016d89e063ffbb2ad1ece336fe0de40e5bd5474`, use uv 0.11.17 and the prepared
encoder environment with Python 3.12.9, Torch 2.11.0+cu128, Transformers 5.22.2,
and driver 575.57.08. Set `SOURCE_MANIFEST="$VIDEO_ROOT/manifest.json"`,
`GPU_UUID` to the approved physical GPU UUID, `QUALIFICATION_JSON` to the
GPU 0 report from the current host boot, and both output paths to fresh empty
directories.

```bash
encoder-cu128/cache_pilot.sh benchmark "$GPU_UUID" "$SOURCE_MANIFEST" \
  "$BENCH_OUTPUT" "$QUALIFICATION_JSON"
encoder-cu128/cache_pilot.sh full "$GPU_UUID" "$SOURCE_MANIFEST" \
  "$FULL_OUTPUT" "$QUALIFICATION_JSON" "$BENCH_OUTPUT/cache-pilot.json"
```

## Results

| Measurement | Result |
| --- | ---: |
| Warm-up trajectories | 1 |
| Timed trajectories | 24 |
| Warm record-processing time | 53.30 s |
| Throughput | 0.450 trajectories/s |
| Benchmark wall time including load and warm-up | 68.68 s |
| Projected record-processing time for 10,000 trajectories | 6 h 10 min |

The projection scales the 24-trajectory measurement linearly. Full-run duration
can vary with filesystem and server load. The timed partial cache occupies
336 KiB on disk. The benchmark and full run are stored on floodcity under
`~/cv_final_project/outputs/s5a-vjepa-benchmark.N2uhNa` and
`~/cv_final_project/outputs/s5a-vjepa-full.ZQix2s`, respectively.
The full run was launched after the benchmark released its GPU lease. Its
final duration and cache audit are pending.
