# 2026-12-15 — Bottle Qwen; Matched latest-frame control

PR [#93](https://github.com/sunildkumar/cv_final_project/pull/93)

## Work and tooling

The agent prepared the immutable checkpoint list, cohort materializer, local
vLLM request and qualification runner, GPU worker, and comparisons. The owner
selected the paper tickets and authorized Floodcity GPU 1 and 3 through 06:55
Eastern on December 16. See the [experiment protocol](../experiments/bottle-qwen.md).

## Agent failures and corrections

A shell-quoted Python command failed while printing already downloaded checkpoint
metadata. A corrected command read the five revisions successfully. Floodcity's
FFmpeg 4.4 requires `-vsync 0` for passthrough, which the materializer uses. The first CPU overlay
lacked torchvision. Reusing the qualified encoder runtime supplied it without changing that runtime. The 4B fast processor then
rejected NumPy outputs. Requesting native PyTorch outputs fixed the processor
proof. Source review also caught the old vLLM config getter and timestamp
precision assumption before GPU launch.

## Human diagnosis and implementation

No teammate code or independent human verification is recorded at this stage.

## Verification and evidence

Local Python syntax and Bash syntax checks passed. Floodcity reported physical
A100 GPU 1 and 3 idle with their existing host and project lock files present.
Runtime installation and checkpoint prefetch were started CPU-only. The full
local CPU pytest suite passed with 644 tests and 9 skips. The development
materializer verified all source clips and exact archived label, prediction
and baseline membership. The 4B CPU processor proof passed both the video
marker-order and exact endpoint image checks.

## Remaining limitations

The GPU qualification, validation run and standalone result are pending.
