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
