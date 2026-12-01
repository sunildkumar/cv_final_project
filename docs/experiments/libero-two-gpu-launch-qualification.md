# LIBERO GPU 2 and two-worker launch qualification

## Question and setup

Can floodcity's GPU 2 run CUDA and headless LIBERO rendering, and can a
host-side dispatcher bind two collectors to the correct devices? GPU 0
had already passed the [six-video pi0 pilot](libero-pi0-collection-pilot.md).

The GPU 2 smoke used source `077e5d260ad132ed2b799ab9307d2b219cc45096`,
the CUDA 12.8 server lock
`213c96482edd8416986a445f6a25c7fb4c19b295c3c379640057b86f7db9e8e9`,
and an A100 80 GB PCIe at physical index 2
(`GPU-8a91270a-7895-efc2-ee25-18d4439e055e`, driver `575.57.08`).
The single neutral action used LIBERO-10 task 0, seed 0 and assets
`0b3ea86be5fe169d0fd036ae63d1070ec09e90f6`. It had no experimental split.

## Reproduce GPU 2 smoke

Use the pinned checkout and locked environment. Acquire the physical GPU 2
lease and create a fresh output directory before the probes.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=2 OMP_NUM_THREADS=2
export LIBERO_CONFIG_PATH="$OUT/smoke/libero-config"
run=(uv run --project server --locked --offline --no-sync python)
timeout 60s "${run[@]}" -c '
import torch
assert torch.cuda.device_count() == 1
assert str(torch.cuda.get_device_properties(0).uuid) == "8a91270a-7895-efc2-ee25-18d4439e055e"
assert torch.ones(64, device="cuda", dtype=torch.bfloat16).sum().item() == 64
'
timeout 120s "${run[@]}" -m cv_final_project.video.server smoke \
  --suite libero_10 --task-query 'alphabet soup and the tomato sauce' --steps 1 \
  --seed 0 --assets-revision 0b3ea86be5fe169d0fd036ae63d1070ec09e90f6 \
  --output "$OUT/smoke"
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,nb_frames \
  -of json "$OUT/smoke/episode.mp4"
```

CUDA selected the expected device and the BF16 operation passed. LIBERO reset,
stepped once, and produced two 256 × 256 H.264 frames. Raw smoke evidence is in
`~/cv_final_project/outputs/libero-gpu2-admission.CMDTB3` on floodcity. This
check used no pretrained policy.

## Production dispatcher admission

The first host-side launch used commit
`c20098365c4442075e2cc4c60b2b43890f037a40`, the same server lock, and the
[production plan](../../configs/video/libero-collection.json) with file SHA-256
`857d60b2ddf0370ccbbef3670ee805b955b9a44be5388b65106af8997ad8fdc7`.
It targets 100 selected trajectories per task with at least 20 observed
successes and 20 attempts without success. Base seed is 2026, with a cap of
150 attempts per task and 600 steps per attempt. The experiment split stays
unassigned. The launch command ran in a detached tmux session with a 12-hour
wall-time cap.

```bash
timeout --signal=TERM --kill-after=60s 12h \
  uv run --project server --locked --offline --no-sync \
  python -m cv_final_project.video.collection_parallel \
  --plan configs/video/libero-collection.json --output "$OUT" --devices 0 2
```

Both workers passed UUID and EGL admission. GPU 0 started task 0 and GPU 2
started task 1. The remaining queued assignments are 2/4/6/8 and 3/5/7/9
respectively. The detached session is `libero-1000` and raw run state is under
`~/cv_final_project/outputs/libero-1000.vvuSbu`. The dispatcher records the
source, devices and full assignments in `.orchestration/*/start.json`.

This is launch and runtime qualification. Production quotas, corpus quality,
and timing across all ten tasks require the completed run. No release,
embedding cache, upload, or W&B run was created during qualification.
