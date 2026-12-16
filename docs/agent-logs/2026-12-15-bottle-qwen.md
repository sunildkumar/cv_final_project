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

The initial 4B and 0.8B smokes exited because vLLM rejected UUID-form CUDA
visibility. NVIDIA and PyTorch ordinal mapping is now checked against the
same physical UUID under the lease. A later 4B validation attempt failed CUDA
initialization with no requests processed. The exact-configuration retry
started scoring. The 2B validation attempts and an 0.8B smoke later encountered the same CUDA
initialization failure on GPU 1. Those starts generated no requests. The
remaining model work moved to GPU 3 with new device-specific qualification
rather than resetting GPU 1. Each failure has its own immutable worker log.

## Human diagnosis and implementation

No teammate code or independent human verification is recorded at this stage.

## Verification and evidence

Local Python syntax and Bash syntax checks passed. Floodcity reported physical
A100 GPU 1 and 3 idle with their existing host and project lock files present.
Runtime installation and checkpoint prefetch were started CPU-only. The full
local CPU pytest suite passed with 644 tests and 9 skips. The development
materializer verified all source clips and exact archived label, prediction
and baseline membership. The 4B CPU processor proof passed both the video
marker-order and exact endpoint image checks. The 4B video and 27B video
vLLM smokes each returned three exact labels and exited zero. The latter
placed 51.75 GiB of checkpoint files in the qualified single-A100 BF16 run,
which had 9,549 MiB free at smoke completion. Four validation arms completed.
A non-scored 4B video echo audit verified all three exact label-plus-EOS
paths on each of two distinct processed training clips. The worktree-local
CPU suite passed with 338 tests and 70 skips for optional dependencies.

## Remaining limitations

The GPU qualification, validation run and standalone result are pending.
