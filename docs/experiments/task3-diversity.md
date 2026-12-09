# How much variation can Task 3 tolerate?

This collection pilot measures simulator success within 520 control steps at 20 Hz. All scenes are exploratory. No model fitting, checkpoint selection or held-out evaluation is involved. The camera, cap, gripper and policy checkpoint stay fixed. There is no additive motor noise.

At revision `b92a60e`, scenes 0–19, 20–39 and 40–59 use original, moderate and aggressive bounds respectively. These names describe proposal widths. Even the original group uses physics validation and the new reset procedure. The respective square side lengths in centimetres are 5/12/20 for the bowl, 2/6/10 for the cabinet, 5/10/15 for the bottle and 2/6/10 for the rack. Arm joint perturbation limits are 0/0.035/0.070 radians. The drawer starts open in all conditions. Rejection and settling can narrow actual coverage. The experiment changes several dimensions jointly and cannot isolate any single placement variable.

Each scene uses seed 1000000 + 100 times its index. Attempts 0, 1, 3 and 4 share policy seed scene seed + 1, with Gaussian latent scales 0.5, 1, 1.5 and 2. Attempt 2 independently repeats scale 1 with scene seed + 2. Compare the matched draws for scale effects. Treat scenes as the independent units. Qualification uses a separate seed range starting at 1100000 and adds native sampling with the paired seed.

## Reproduction

Use the locked server environment with access to the pinned assets and policy. Set UV_PROJECT_ENVIRONMENT if reusing the server environment. From the collection checkout, run qualification first. For the pilot run one worker per available GPU with a distinct shard index from 0 through 5, preserving each scene on one GPU. The original shared output root is ~/cv-task3-diversity/outputs on Bumbershoot.

```bash
export TORCH_COMPILE_DISABLE=1
scripts/task3-worker.sh "$GPU_UUID" --output outputs/qualification --diversity qualification --scenes 40
scripts/task3-worker.sh "$GPU_UUID" --output outputs/pilot --diversity pilot --scenes $(seq "$SHARD" 6 59)
# From the reporting revision with the server interpreter and absolute artifact root
export PYTHONPATH=src
python -m cv_final_project.video.diversity_audit "$ROOT/qualification" --qualification
python -m cv_final_project.video.diversity_audit "$ROOT/pilot"
```

## Results

The complete pilot contained 60 distinct initial images and 300 verified episodes. All 203 unsuccessful episodes reached the environment limit. Each scale column gives successes out of 20. A mixed scene has both outcomes across its five attempts.

| Bounds | 0.5 | 1 | Independent 1 | 1.5 | 2 | Success / 100 | Mixed / 20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 16 | 12 | 19 | 9 | 10 | 66 | 14 |
| Moderate | 6 | 6 | 3 | 5 | 5 | 25 | 10 |
| Aggressive | 1 | 2 | 2 | 1 | 0 | 6 | 3 |

The widest proposals mostly produced scenes where every rollout timed out. That makes the starting configuration a potentially strong shortcut for forecasting. For more matched successes and timeouts, test widths between original and moderate. Differences between the two unit-scale draws caution against picking a scale from these small samples. Physical validity does not establish that every accepted scene is solvable.

The audit verified all receipt identities, proposal replay, file hashes, matched initial images, action equality, paired noise prefixes, independent draw separation, terminal labels and frame-aligned predicates. Shards 0–3 ran on Bumbershoot1 GPUs 0–3 and shards 4–5 on Bumbershoot2 GPUs 0–1. The output plan pins policy 45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f and assets 0b3ea86be5fe169d0fd036ae63d1070ec09e90f6. No larger collection was run.

Qualification on a single aggressive scene on Bumbershoot1 produced six capped rollouts, all 520 actions long. Explicit scale 1 matched native sampling exactly across the full action sequence. The audit checked action equality before and after the motor interface, matching noise prefixes, reset identity and file integrity. The first rollout's nine observables covered 521 frames and reproduced the simulator goal conjunction exactly. Their collection took 51.15 ms of 27.47 s (0.19%, excluding validation and serialization) and used 88,815 bytes compressed. The drawer closed but the bowl never entered it. Qualification tests implementation fidelity only.
