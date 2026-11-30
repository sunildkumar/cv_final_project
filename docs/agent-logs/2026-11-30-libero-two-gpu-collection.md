# 2026-11-30 — LIBERO two-GPU collection

PR [#31](https://github.com/sunildkumar/cv_final_project/pull/31)

## Work and tooling

Sunil asked to split production collection across GPUs 0 and 2 and run it
directly on floodcity in tmux. Codex added a host-side dispatcher using the
existing collector CLI, production plan, and GPU lease paths. The two workers
write disjoint tasks under one collection root. The runbook covers launch,
detachment, monitoring and restart.

## Agent failures and corrections

Inspection found that the pinned robosuite couples its EGL index to the CUDA
visibility string. The dispatcher uses numeric masks with PCI ordering and
checks both the CUDA UUID and EGL mapping before starting each worker.

## Human diagnosis and implementation

Sunil selected GPUs 0 and 2 and the host-side execution workflow. No human
code review is recorded yet.

## Verification and evidence

- Four focused CPU tests covered exclusive leases, resume identity, task
  dispatch ordering, and failure handling. Core passed 162 tests with 17
  skips. Encoder CPU passed 300 tests with two skips.
- A neutral one-step LIBERO run on physical GPU 2 verified the CUDA mask,
  EGL rendering, and a two-frame 256 × 256 H.264 file. Its raw output is at
  `~/cv_final_project/outputs/libero-gpu2-admission.CMDTB3` on floodcity.
- GPU 0 previously passed the
  [pi0 collection pilot](../experiments/libero-pi0-collection-pilot.md).
- The detached `libero-1000` tmux run passed both GPU admissions and started
  task 0 and task 1. See the [launch qualification report](../experiments/libero-two-gpu-launch-qualification.md).

## Remaining limitations

A successful neutral run checks the GPU 2 runtime. Production outcomes,
runtime across all ten tasks, release verification and publication depend
on the full collection.
