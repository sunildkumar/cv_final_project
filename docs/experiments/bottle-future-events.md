# Future tipping and cabinet-support readouts

## C2c assignment

The horizons agent owns implementation, CPU verification, remote execution,
artifact replay and this report. The physical agent continues monitoring E6.
The root agent approved this protocol before fitting. The horizons agent also
owns the ticket closure, Agent Log and coordinated draft PR update. C1b proceeds
in parallel under a separate assignment.

## Frozen protocol

How much future tipping and cabinet-support information does a fixed linear
probe recover from each two-second forecast? Extend the
[physical-state study](bottle-physical.md) on the exact same continuous v1
cohort and fixed checkpoints. Use all 33,043 matched training windows from
700 scenes and the same 1,429 matched validation windows from 30 scenes.
Use vision embeddings as the only model input. Use simulator telemetry
as probe training targets, validation truth and a separately named
persistence benchmark. Use no test data and no new embedding extraction
or predictor fitting.

At the endpoint of each 16-frame clip, use the instantaneous predicates
from `bottle_cache_pilot.states`. Tipping is world-vertical alignment
`object_rot[2, 2] <= 0.5`, equivalent to at least 60° of tilt. Cabinet
support is the conjunction of target contact and simulator success.
These states are evaluated at the matched future endpoint (+40 frames,
2 seconds at 20 Hz), including for the current-feature readout. Neither
predicate requires the terminal event to lie in the forecast window.
Support is a simulator proxy and excludes target contact on a failed
placement. An episode can have many positive windows for the same state.

Reuse the physical study's label, plan, pooled index, feature, receipt,
and observable verification. Fit two readouts independently on
standardized true future global embeddings using the physical study's
FP64 ridge solver. Standardize with population moments of training true
future embeddings, replacing scales below 0.000001 with 1. Use binary
targets −1 and +1, total weight 0.5 per training class, ridge penalty
0.01 with an unpenalized intercept, and a fixed zero threshold. Require
both training classes. Fit one closed-form solution per target, with no
validation-based model or threshold selection.

Apply those frozen readouts to matched current globals, true-future
globals, and predicted globals from the fit audit's MLP, guided MLP,
spatial Transformer and CVAE, at all three fixed seeds 2026, 2027 and
2028. The spatial Transformer sees only the current spatial grid in
addition to the current global embedding. The CVAE uses its fixed 16-draw
prior average. Reuse saved model normalization and invert it before
applying the probe. The frozen current readout provides a common
representation comparison. Include the majority future training class
and current exact simulator-state persistence controls.

Primary metric is validation window balanced accuracy for each target.
Also report positive recall, precision, specificity, confusion counts,
and positive window, episode and scene support on each split. Score each
forecast seed separately and average its metrics over the three fitted
seeds. Use 2,000 paired scene bootstrap draws with seed 2026 for 95%
percentile intervals on balanced accuracy and recall differences from
current. Share draws across methods and seeds within the matched cohort.
Omit draws where the relevant denominator is zero and report defined
draw counts. Repeated validation windows, previously used validation
scenes, rare subtypes and a single frozen readout limit interpretation.
This measures two-second endpoint state recoverability under a fixed
probe, with no estimate of event anticipation or intervention quality.

## Acceptance checks

- Verify digests and complete row, endpoint, scene and episode alignment.
  Match validation membership exactly against the existing physical-state
  archive and check predictor replay MSE by seed against the fit audit.
- Verify both probe solves, frozen feature normalization, clipping-free
  signed scores, fixed threshold and matched control inputs on CPU.
- Archive both endpoint targets, predictions, split support, bootstrap
  draw counts, checkpoints and observable hashes. Independently recompute
  the headline metrics and paired intervals from saved rows.
- Use a pinned clean source revision, the locked training environment
  and at most three CPU threads on the remote host. Publish the source,
  command, output location, completed process receipt and W&B run.
