# LIBERO-10 continuation for tasks 6 and 8

## Question and protocol

Could the two tasks that never started in the
[original collection attempt](libero-1000-collection-attempt.md)
meet their quotas under the original protocol? Both were queued behind
task 4 on GPU 0. When task 4 hit the 150-attempt cap with 19 successes,
the dispatcher stopped launching new tasks. The continuation assigned
task 6 to GPU 0 and task 8 to GPU 2. It used the existing worker directly
with explicit task IDs and the original shared collection directory.

Execution commit `c20098365c4442075e2cc4c60b2b43890f037a40` and server lock
`213c96482edd8416986a445f6a25c7fb4c19b295c3c379640057b86f7db9e8e9`
match the original run. The unchanged [production plan](../../configs/video/libero-collection.json)
has file SHA-256 `857d60b2ddf0370ccbbef3670ee805b955b9a44be5388b65106af8997ad8fdc7`
and canonical digest `1e0bb08838e2aaf9e2dc14e9c0d51b3fc77308c6403c0f1320a0b61bf7277a30`.
It targets 100 videos per task with at least 20 successes and 20
non-successes, 80 initial natural attempts, at most 150 attempts per
task, and at most 600 steps per rollout at 20 Hz. The base seed, policy
and asset revisions, and outcome rules are unchanged. The experimental
split remains unassigned.

## Reproduce

Use the original pinned checkout and prepared CUDA 12.8 server environment.
The detached `libero-6-and-8` tmux session held the shared dispatcher
lease and the two GPU leases, checked CUDA and EGL device identity,
and ran the following worker command once with `gpu=0 task=6` and once
with `gpu=2 task=8`. Each target task directory was absent at admission.
Use a fresh collection directory for a new experiment. The original
run and the continuation used the existing shared directory.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu"
timeout --signal=INT --kill-after=60s 2h \
  uv run --project server --locked --offline --no-sync \
  python -m cv_final_project.video.collection collect \
  --plan "$OUT/.orchestration/plan.json" --output "$OUT" --task-id "$task"
```

The 2-hour wall-time limit was in addition to the existing per-task and
per-rollout caps. Logs, admission records and the exact tmux wrapper are
at `~/cv_final_project/outputs/libero-1000.vvuSbu/.orchestration/recovery-06-08.rotfE1`
on floodcity.

## Results

| LIBERO-10 task | GPU | Recorded and selected | Success | Time limit without success | Worker wall time (s) | Mean rollout excluding first attempt (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 0 | 100 | 28 | 72 | 1,707 | 14.28 |
| 8 | 2 | 100 | 29 | 71 | 1,368 | 10.87 |

The continuation completed both tasks in **28 min 27 s** of worker wall
time. All 200 rollouts followed the natural policy. There were zero
collection errors. The existing receipt reader verified video and
trajectory checksums, simulator outcomes and alignment, and recomputed
selections agreed with both task reports. Both GPU leases were released.

Nine tasks now have **900 selected videos**. Task 4's report SHA-256 remained
`fa6a0f45840d8f1d13eaa8c06f4abdebccfe245c54be32759f2eb23a54577c1a`.
It still records 19 successes at the original cap. No further attempts
were run on task 4. The full release remains incomplete. No W&B run,
embeddings or upload was generated.
