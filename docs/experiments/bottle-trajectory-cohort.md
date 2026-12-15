# Time-matched bottle trajectory geometry

## C1b frozen protocol

Measure whether actual bottle-rollout embeddings two seconds apart are
closer within a trajectory than across trajectories, and whether the
between-trajectory distance differs for successful and failed rollouts.
Use the released [fit-audit](bottle-fit-audit.md) matched development
validation cohort from continuous v1. Use its actual global current and
future clips. No forecast replay, new fit, encoder run, or test access.
Use the [I8 training-only PCA](bottle-trajectory.md) for figures and the
original 1,024-dimensional space for distance estimates.

Classify episode outcome by the first terminal event in the released
development event inventory. Keep completion and failure episodes with
all five exact matched origins at frame 15, 25, 35, 45, and 55
(0.75–2.75 s at 20 Hz). Require the terminal confirmation to occur
strictly after frame 95 so that every origin and +40-frame target
precedes it. Exclude censored episodes. Within each validation scene,
keep the lexicographically first episode that meets these conditions
without preference for outcome. Report scene and episode counts by outcome
before and after eligibility, and counts and reasons for exclusions.
Apply every comparison to this same fixed cohort and exact times. If
either outcome has fewer than two eligible scenes, report the observed
support and stop the comparative analysis. This design controls elapsed
clip time and excludes confirmed terminal states. It can still reflect
preterminal phase differences and conditions on surviving through 4.75 s.

For each outcome and fixed origin, compare these descriptive distances.

| Comparison | Anchor | Reference |
| --- | --- | --- |
| Within trajectory | Current clip | Same episode, +40-frame clip |
| Between, same outcome | Current clip | Different scene of the same outcome, +40-frame clip |
| Between, other outcome | Current clip | Different scene of the other outcome, +40-frame clip |
| Same-time controls | Current clip | Different scene, same frame, stratified by reference outcome |

All between-scene comparisons use the full directed set of eligible
anchor/reference scene pairs. Use RMSE between the raw embedding
coordinates, equivalent to Euclidean distance divided by the square root
of the feature dimension. Equal-weight origins and scenes within each
outcome. Primary contrast is same-outcome between minus within at the
same two-second lag. Secondary contrasts are other-outcome minus
same-outcome between scenes at two seconds and at zero lag.
Report per-outcome support, per-origin sensitivity, absolute distances,
and contrasts with 95% percentile intervals from 2,000 stratified
scene-level Bayesian bootstrap draws (independent unit exponential
weights, NumPy default_rng seed 2026). Preserve the same draw weights
across comparisons and exclude the self diagonal before normalization.
These intervals condition on the fixed support, event rules and cache.
They describe previously studied validation scenes.

Show all eligible preterminal trajectories from 0.75 through 4.75 s on
shared training PCA axes with identical scales. Use separate success and
failure panels, individual paths and a time-indexed group mean path, equal
scene weight, and visibly marked time direction. Display support and
variance captured. Include a compact distance comparison with uncertainty
if the data support both outcome strata. Assign source and target time by
cached clip endpoints, never by row position or percent of episode
duration.

Accept C1b once actual cohort identities, replayed labels, endpoint
alignment, unique scenes and matching time support are verified, results
and figure labels agree with the distance protocol, and results are
reproducible from the pinned source and artifacts. The run budget is one
CPU replay with at most two threads and a local render.

## Validation results

The pinned cohort had 1,429 matched windows across 150 attempts in 30
validation scenes. Of those attempts, 57 completed (26 distinct scenes),
88 failed (29 scenes), and five were censored (three scenes). These scene
counts overlap because multiple attempts can belong to one scene.

The fixed landmark rule excluded all five censored attempts and 67 early
failures, including 64 unrecovered misses and three early tips. It excluded
no attempts for missing landmarks after those filters. The one-episode
rule removed 35 successful and 16 failed duplicate-scene attempts,
leaving 22 successes and five failures across 27 distinct scenes.
The successes were stable upright placements and all five selected
failures were tips. There were five matched two-second windows per scene,
for 110 successful and 25 failed windows. The same-outcome between-scene
controls had 462 success and 20 failure directed pairs per origin. The
cross-outcome controls had 110 directed pairs per origin for each anchor
outcome. The pairs share scenes and the bootstrap weights reflect that
dependence.

Distances below are RMSE per raw embedding coordinate. Parentheses give
95% Bayesian scene-bootstrap percentile intervals.

| Distance or contrast | Success anchors (22 scenes) | Failure anchors (5 scenes) |
| --- | ---: | ---: |
| Within trajectory, 2 s | 0.21471 (0.20577, 0.22500) | 0.23400 (0.22126, 0.24953) |
| Between, same outcome, 2 s | 0.25825 (0.24767, 0.26895) | 0.26693 (0.24614, 0.28847) |
| Between, other outcome, 2 s | 0.25905 (0.24809, 0.27168) | 0.26232 (0.24979, 0.27546) |
| Between, same outcome, same time | 0.21093 (0.19752, 0.22370) | 0.19688 (0.16309, 0.23045) |
| Between, other outcome, same time | 0.20311 (0.19046, 0.21759) | 0.20311 (0.19046, 0.21759) |
| Same-outcome between minus within, 2 s | +0.04354 (+0.03527, +0.05234) | +0.03293 (+0.01848, +0.04874) |
| Other outcome minus same outcome, 2 s | +0.00081 (−0.01017, +0.01351) | −0.00461 (−0.02311, +0.01348) |
| Other outcome minus same outcome, same time | −0.00781 (−0.01953, +0.00564) | +0.00623 (−0.02349, +0.03777) |

The primary contrast was positive at each of the five origins for both
groups. It ranged from +0.04000 to +0.04575 for success anchors and
+0.02819 to +0.03875 for failure anchors. The cross-outcome contrasts
changed sign across some origins and all four aggregated intervals
included zero. The figure shows overlapping trajectory clouds in the
shared PCA. The plane holds 34.28% of training-current variance. Neither
the overlap nor the raw-space distance comparison establishes outcome
separability for other readouts or later times.

Within-episode embeddings can share static scene appearance, initial
layout, and other rollout-specific context. The difference from
between-scene distances combines these sources with trajectory changes.
The late-terminal condition removed most failed attempts and the eligible
failure set is small. Elapsed time is fixed, but earlier preterminal
phases can differ across episodes. The results describe late-terminal
development rollouts and do not represent early misses or unobserved
validation or test scenes.

## Reproduction and verification

Replay source `c84963aa84884af7fb4847ce634b9fd2c7200694` on Bumbershoot2
CPU. The PCA archive came from the [I8 replay](bottle-trajectory.md) at
`15b7a0c068ecee8f9f9e994c9e0e4089b79de7f8`. The replay regenerated the
frozen labels from the pinned development event inventory and verified
the cached global features. It recomputed the PCA from training currents
and verified the saved I8 center and basis before projecting any
validation points. A separate direct check of the raw cache verified the
27 unique scene identities, all 135 exact origin/target pairs, all plotted
PCA coordinates, and every absolute distance at each origin and across
origins. The figure was inspected at its rendered size.

From the pinned checkout, set `OUT` to a fresh path and run:

```bash
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=''
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-lightning-cu128"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
"$uv" run --project training --locked --no-sync python -u -m cv_final_project.bottle_trajectory_cohort \
  "$HOME/cv-bottle-stream-pilot/outputs/pilot" \
  "$HOME/cv-bottle-raw-cache/outputs/v1/pooled" \
  "$HOME/cv-bottle-raw-events/outputs/events.json" \
  "$HOME/cv-bottle-trajectory-15b7a0c/outputs/pca.npz" "$OUT"
```

The Bumbershoot2 evidence is
`~/cv-bottle-trajectory-cohort-c84963a/outputs/cohort.json`. It records
input digests, episode dispositions, included row IDs, time support,
two-dimensional coordinates, and all per-origin and aggregate distances.
Copy this JSON locally and render using the plot script from this branch:

```bash
uv run --no-project --with matplotlib==3.11.2 python scripts/plot-bottle-trajectory-cohort.py \
  outputs/bottle-trajectory-cohort/cohort.json outputs/bottle-trajectory-cohort/cohort.png
```
