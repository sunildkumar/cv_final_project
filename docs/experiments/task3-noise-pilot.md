# Task 3 Gaussian action noise pilot

## Question and protocol

Can modest zero-mean Gaussian action perturbations diversify execution while
retaining successful trajectories? On ten newly seeded LIBERO Task 3 scenes
outside the production splits, collect five attempts per scene. Compare one clean
attempt with two at standard deviation 0.02 and two at 0.05 in normalized action
units. Independently perturb six continuous pose components every control step,
clip to simulator bounds, and preserve the gripper command. Each attempt also
uses a different policy seed, so differences include policy sampling variation.
The endpoint is simulator success before the 520-step (26 s) cap. Stop on
success or simulator termination. Include all outcomes and inspect time to
success among successes. This pilot fits no model.

## Reproduction

Use source revision `1e74ddb`, server lock and the pinned policy/assets in
`configs/video/libero-collection.json`. Follow [server setup](../libero-collection.md).
On four free A100s run one command per GPU with the appropriate physical UUID
and the corresponding scene list (0 4 8, 1 5 9, 2 6, 3 7). Worker metadata
and seeds are saved in each receipt. The schedule uses scene seed 900000 +
100 times scene index, then adds 1–5 for policy and 11–15 for noise.

```sh
scripts/task3-worker.sh "$GPU_UUID" --output outputs/pilot-v2 --pilot \
  --low-noise 0.02 --moderate-noise 0.05 --scenes 0 4 8
# After collection, switch to the audit revision in the same checkout.
git switch --detach e73e086
uv run --locked python scripts/audit-task3.py outputs/pilot-v2 --count 10 --legacy-pilot
```

The shared artifact directory is `floodcity-p:~/cv-task3-pilot/outputs/pilot-v2`.


Workers used the existing locked environment at
`~/.local/share/cv_final_project/checkouts/libero-two-gpu.2MWM1b/server/.venv`
via `UV_PROJECT_ENVIRONMENT` with this checkout first on `PYTHONPATH`.
The explicit legacy flag reproduces the gripper clipping described below.

## Qualification failures

Offline startup failed at the HF asset metadata request. Online metadata
resolution worked. An early startup was interrupted to add explicit CUDA/EGL
mapping checks. At revision `62e5d66` all four workers rejected their second
attempt after native seeded resets produced different simulator states. Those
four initial episodes under `outputs/pilot` are excluded. Revision `1e74ddb`
persists the settled MuJoCo state and model body placements, restores them on
every attempt, and checks exact replay of the initial physics state and raw RGB
image. Retain each snapshot for replay because the seed alone is insufficient.

## Visual spot checks

The data agent inspected sampled frames from scene 1 attempt 0 (clean success)
and scene 0 attempt 4 (moderate noise, timeout). Both show the open drawer,
bowl approach, and transfer toward the drawer. The timeout includes an
extended drawer interaction. No human review or exhaustive visual audit has
been recorded. A timeout marks the episode budget and cannot date an
irrecoverable failure.

## Results

All 50 receipts passed the audit at `e73e086`. Each scene had a distinct
initial image and state. All five attempts within each scene matched their
initial image and state hashes. Nine scenes had both outcomes. Across 40
within-scene intervals between consecutive receipts the mean was 10.03 seconds
and median 8.53 seconds, excluding cold starts and scene transitions.

| Noise standard deviation | Success | Timeout | Median successful completion (s) | Range (s) |
|---:|---:|---:|---:|---:|
| 0 | 6/10 | 4 | 14.58 | 10.75–25.40 |
| 0.02 | 11/20 | 9 | 11.30 | 10.40–15.85 |
| 0.05 | 10/20 | 10 | 11.75 | 10.75–14.60 |

Both noise levels retained useful numbers of successes and timeouts. The pilot
supports proceeding with these levels for diversity of outcomes. Successful
noisy trajectories still cluster near 11 seconds, and the longest successful
trajectory was clean. Retain elapsed time as a control. Ten scenes and different
policy seeds limit causal conclusions.

The first complete audit flagged clipping of out-of-range gripper magnitudes in
the inherited noise helper. It affected 5,205 of 18,916 total actions, preserving
every sign. The installed robosuite Panda gripper uses the sign to update its
command. Audit revision `e73e086` checks the original clipped action stream
exactly when explicitly requested for this pilot. Subsequent Task 3 collection
preserves the raw gripper value. The corrected path passed a CPU regression test
and awaits GPU qualification. No W&B training runs were involved.
