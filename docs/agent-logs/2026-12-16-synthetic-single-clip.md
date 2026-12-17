# 2026-12-16 — Synthetic forecasting; Single-clip rerun

## Work and tooling

Codex documented the approved comparison and implemented extraction, fitting and evaluation in the dedicated Git worktree. Tools include Git, SSH, tmux, uv, PyTorch, torchvision, Transformers and W&B. The supervising agent coordinated authorization and reviewed the planned training bounds.

## Agent failures and corrections

The Mac default Git SSH identity failed to authenticate. HTTPS with the GitHub credential helper was available for the feature branch.

## Human diagnosis and implementation

No human implementation or verification has been recorded.

## Verification and evidence

On Bumbershoot2, the S5 source and cache manifests matched the published SHA-256 digests. See the [SYN-R1 protocol](../experiments/synthetic-single-clip.md).

## Remaining limitations

The previous S5 campaign has evaluated these test trajectories. The current comparison uses one seed.

## CPU qualification and launch

The locked local suite passed with 363 passed and 76 skipped. A Torch-enabled CPU run on Bumbershoot2 passed all three focused tests, covering the inclusive auxiliary alignment, matched XY initialization, shared gradient, centroid orientation, and paired bootstrap. The existing pinned encoder runtime and preloaded V-JEPA2 revision were available. The ImageNet weight download was verified against the filename hash prefix and its full SHA-256 was recorded. Extraction startup was verified using the tmux session, process PID, project and host lock receipt, GPU UUID, utilization and completed cache progress. The fit continuation was staged in its own tmux session and uses an independent checkout.
