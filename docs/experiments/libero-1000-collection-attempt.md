# LIBERO-10 two-GPU collection attempt

## Question and protocol

Can the pinned pi0 policy generate the planned 1,000-video LIBERO-10 corpus
with at least 20 successes and 20 rollouts without success per task?
The [production plan](../../configs/video/libero-collection.json) sets 100
selected videos, 80 initial natural rollouts, and at most 150 attempts per
task. Each attempt is capped at 600 control steps at 20 Hz. The base seed is
2026. Experimental split is unassigned. The simulator's task predicate
determines success. The collection and selection rules are unchanged from
PR #29. All observed attempts followed the unmodified policy because the
failure quota was already met by the end of the initial natural block on
each task that reached that point.

## Reproduce

Use execution commit `c20098365c4442075e2cc4c60b2b43890f037a40`,
the CUDA 12.8 server lock
`213c96482edd8416986a445f6a25c7fb4c19b295c3c379640057b86f7db9e8e9`,
and the production-plan file SHA-256
`857d60b2ddf0370ccbbef3670ee805b955b9a44be5388b65106af8997ad8fdc7`.
The canonical plan SHA-256 is
`1e0bb08838e2aaf9e2dc14e9c0d51b3fc77308c6403c0f1320a0b61bf7277a30`.
The policy revision is
`lerobot/pi0_libero_finetuned@45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f`
and the scene assets are
`lerobot/libero-assets@0b3ea86be5fe169d0fd036ae63d1070ec09e90f6`.
The dispatcher used A100 80 GB PCIe devices 0 and 2 on floodcity
with NVIDIA driver `575.57.08`. The
[launch qualification](libero-two-gpu-launch-qualification.md)
records the device identities and tmux setup.

```bash
uv sync --project server --locked
timeout --signal=TERM --kill-after=60s 12h \
  uv run --project server --locked --offline --no-sync \
  python -m cv_final_project.video.collection_parallel \
  --plan configs/video/libero-collection.json --output "$OUT" --devices 0 2
```

Use a fresh output root for an independent run. Resume binds the original
code commit and plan. Changing `max_attempts_per_task` changes both the plan
identity and the per-task seed offsets, so a revised budget requires an
explicit continuation protocol to preserve existing work.

## Results

The run exited after **6,291 s (1 h 44 min 51 s)**. Seven tasks completed.
Task 4 reached the 150-attempt cap with 19 of the required 20 successes.
The dispatcher stopped starting new tasks. Task 9, already in flight,
finished. Tasks 6 and 8 remained queued. The GPUs were idle after exit.

| LIBERO-10 task | Recorded | Success | Time limit without success | Selected | Mean rollout time excluding first attempt (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 109 | 20 | 89 | 100 | 12.96 |
| 1 | 100 | 31 | 69 | 100 | 11.22 |
| 2 | 100 | 56 | 44 | 100 | 8.73 |
| 3 | 100 | 65 | 35 | 100 | 8.08 |
| 4 | 150 | 19 | 131 | 0 | 13.55 |
| 5 | 100 | 61 | 39 | 100 | 7.60 |
| 6 | 0 | 0 | 0 | 0 | — |
| 7 | 114 | 20 | 94 | 100 | 10.54 |
| 8 | 0 | 0 | 0 | 0 | — |
| 9 | 100 | 40 | 60 | 100 | 9.91 |
| **Total** | **873** | **312** | **561** | **700** | — |

The 700 selected videos contain 293 successes and 407 timeouts. There were
zero collection errors and zero interventions. The aggregate describes
a quota-driven, partial collection under one seed schedule. It does not
estimate an unbiased success rate across LIBERO-10. The attempt did not
produce a full release, embeddings, an upload, or a W&B run.

All task reports were checked against individual receipts. The collector's
`read_receipt` verified video and trajectory checksums, simulator outcomes,
and alignment for all 873 attempts. `select_episodes` reproduced every listed
selection. Raw artifacts
are under `~/cv_final_project/outputs/libero-1000.vvuSbu` on floodcity,
including the plan, dispatcher and task logs, per-attempt artifacts and
the terminal exit record. The collection root occupied 346 MiB as reported
by `du -sh`.
