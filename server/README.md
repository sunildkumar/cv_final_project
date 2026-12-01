# NVIDIA Linux server environment

Run from the repository root. This environment is separate from the ordinary
CPU test environment and pins the inspected LeRobot source and its dependencies.

```sh
nvidia-smi
uv sync --project server --locked
uv run --project server --locked python -m cv_final_project.video.server preflight \
  --output outputs/server-preflight
```

Then follow the [video pipeline runbook](../docs/video-pipeline.md):

1. `tasks`: enumerate real task names/IDs.
2. `smoke`: load BDDL, reset/step/render, record a neutral-action video.
3. `video inspect`: verify clip shapes/timestamps and inspect a preview.
4. `video encode`: extract one window using the pinned pretrained V-JEPA encoder.
5. `rollout`: run a LIBERO-adapted pretrained policy and record new trajectories.

The lock uses PyPI torch 2.15.0/CUDA 13 runtime packages. Check driver compatibility
before installing large dependencies. Core-only or `encoder-cpu` root commands
are not the GPU server environment. Never combine the mutually exclusive root
`encoder` and `encoder-cpu` extras. No driver installation or remote access is
automated. Linux simulator/policy runs and real pretrained inference have not
yet been executed by this agent; the runbook distinguishes local evidence from
checks your partner must run.
