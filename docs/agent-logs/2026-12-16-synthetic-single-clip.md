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

SYN-R1-review was an independent code review by Sol, assigned by the supervising agent. The review found no blocking issue with frame timing, split and trajectory pairing, model inputs, selection sealing, or fixed-checkpoint scoring. It noted that the ImageNet weight check is enforced by the launcher and that the fit CLI records the declared digest. No human verification is claimed.

A separate development-fixture audit regenerated train/000000, train/002599, validation/000000 and validation/001846 from the pinned dataset configuration. Decoded frames 9, 36, 72 and 99 exactly matched the renderer output for all four trajectories. The frame-99 target XY matched the simulator within 1e-12 px. The audit used only development trajectories.

## Completed experiment verification

Extraction completed 5,000 training and 2,500 validation clips. The separate fit worker reacquired the two locks and ran the direct, joint and ResNet18 fits. Their best validation epochs were 40, 43 and 5. Their final epochs were 50, 53 and 15. W&B synced all three training and validation histories. The sealed test evaluator ran once and exited with status 0. The GPU showed no worker process and both locks were independently available after completion.

Sol independently audited the raw files from Bumbershoot2. The audit reproduced all four test errors and the 10,000-draw paired bootstrap and verified artifact digests, trajectory identities, test separation, and the validation checkpoints and stopping rules. The detailed [experiment report](../experiments/synthetic-single-clip.md) records scores, run links and artifact identities. The first visualization used a light target marker that was hard to distinguish in the legend. A separate zoomed rendering from the existing test frames and predictions uses an outlined ground-truth star and preserves the original scoring artifacts.

## SYN-R2 label-efficiency extension

The supervising agent wrote the protocol and assigned implementation, launch and verification to synthetic_rerun. The agent reused R1 training and test embeddings and implemented a separate label bank, independently cycled XY batches, and a sealed all-selection test release. The locked local suite passed with 363 passed and 77 skipped. The Bumbershoot2 CPU preflight passed all three focused tests. Replacing all unlabeled XY with NaN produced exactly identical metrics and updated weights for both direct and joint. Nested membership and matching batch sizes were also checked. The agent confirmed the first W&B run and live compute PID after launch under both existing GPU locks. See the [SYN-R2 report](../experiments/synthetic-label-efficiency.md).

All 24 SYN-R2 fits synced to W&B, and the one sealed test stage exited 0. The GPU was idle and both locks were available after the worker exited. A separate reconstruction verified the nested labeled IDs against the R1 trajectory bank, test identities and labels, all checkpoint hashes, the earliest validation minima and immediate patience stops, all paired errors and all four 10,000-draw intervals. The plotting tool reads only the frozen histories and test summary. Its outputs were rendered and visually checked. No human implementation or verification is recorded.

The independent SYN-R2 reviewer passed the code and artifact audit. The reviewer checked all 12 seed-by-budget memberships, all 24 fit histories and associated hashes, and reproduced the reported scores and bootstrap intervals. The audit found no findings that block reporting. The report clarifies that the cache loader checks finiteness across the cached XY array as an integrity check, while the training update and metric paths get only the selected labels.
