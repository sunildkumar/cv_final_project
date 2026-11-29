# 2026-11-24 — Parallel V-JEPA cache

PR [#18](https://github.com/sunildkumar/cv_final_project/pull/18)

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
GPU 0 briefly reported residual utilization after its successful smoke run,
so the first shard launch refused admission. The coordinator retried that
shard after the device was idle, preserving the live GPU 2 shard. The launcher
now waits for two idle readings after its smoke run. That change passed
five local shell mocks.
The training dispatch initially received a path that the parallel merge creates
only at finalization. Its replacement waits for the actual merge exit receipt
before invoking the pinned Lightning continuation.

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
- Recovery verified all 1,293 original archives. GPU 0 passed its own
  bounded parity run. Live checks saw 34 new archives on GPU 0 and 66 on
  GPU 2, with the merge and training dispatch waiting for both shards.

## Remaining limitations

The full-corpus cache and model comparison are underway. Results from the
bounded throughput benchmark are hardware and workload specific.
