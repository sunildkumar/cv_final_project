# 2026-11-24 — Parallel V-JEPA cache

## Work and tooling

Sunil authorized a throughput sweep on floodcity GPU 2, followed by moving
the remaining work to GPUs 0 and 2. Three Codex agents built the guarded
benchmark, cache recovery and merge, and the resume launcher. A separate
review compared recovery against the original writer. The coordinating agent
prepared the pinned server checkouts, ran the benchmark, and managed the
handoff to the existing Lightning campaign.

## Agent failures and corrections

The original writer only emitted a manifest at the end of the run. Recovery
now reconstructs metadata from the source and verifies complete archives
before copying their bytes. Review found a terminal write can leave a valid
ZIP container with missing members or bad CRC. Recovery rerenders that
structurally incomplete terminal record while rejecting mismatched sample
identity. A test also initially imported the optional training stack during
base CPU collection. The loader assertion now skips when PyTorch is absent.

## Human diagnosis and implementation

Sunil proposed testing larger batches and using both GPUs. No human code
review or manual verification has been recorded.

## Verification and evidence

- Clean base CPU suite passed 118 tests with 11 skips. Encoder CPU suite passed
  223 tests with one skip.
- Bash syntax for the two launchers passed. The encoder workflow lock is
  unchanged and validated successfully.
- Targeted tests cover grouped and partial batches, parity thresholds, sealed
  and truncated ZIP recovery, exact coverage, cross-split fingerprints, and
  compatibility with the existing training loader.

- The [throughput report](../experiments/s5a-parallel-cache-throughput.md)
  records the GPU 2 sweep. Batch 2 had the highest measured throughput.
  All four profiles passed the frozen parity checks.
- The original worker was interrupted after the GPU 2 benchmark released
  its lease. Its exit receipt is 143 and its output remains available for
  audit. The replacement cache uses its own checked-out producer and fresh
  output directories.

## Remaining limitations

The full-corpus cache and model comparison are underway. Results from the
bounded throughput benchmark are hardware and workload specific.
