# NVIDIA Linux server environment

Run from the repository root. This environment is separate from the ordinary
CPU test environment and pins the inspected LeRobot source and its dependencies.

```sh
nvidia-smi
uv sync --project server --locked
uv run --project server --locked --no-sync python -m cv_final_project.video.server preflight \
  --output outputs/server-preflight
```

Then follow the [video pipeline runbook](../docs/video-pipeline.md):

1. `tasks`: enumerate real task names/IDs.
2. `smoke`: load BDDL, reset/step/render, record a neutral-action video.
3. `video inspect`: verify clip shapes/timestamps and inspect a preview.
4. `video encode`: extract one window using the pinned pretrained V-JEPA encoder.
5. `rollout`: run a LIBERO-adapted pretrained policy and record new trajectories.

The lock targets Linux x86-64 and ARM64. It uses PyTorch 2.11.0 and
torchvision 0.26.0 CUDA 12.8 wheels and CPU TorchCodec 0.17.0. Use a driver that
supports CUDA 12.8. The simulator requires EGL for headless rendering.
Keep this environment separate from the root CPU, training, and encoder
environments. Use a fresh checkout or an explicit `UV_PROJECT_ENVIRONMENT`
if another job uses the checkout's default `server/.venv`.
