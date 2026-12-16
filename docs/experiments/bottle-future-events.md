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

## Reproduction

The exact source for the run is
`10065522d301f5d72e331776278aae9f396bf4b9`. From a clean checkout at that
revision on Floodcity, run the worker under the pinned training environment.
It loads the private W&B key from the ignored project `.env`, disables
CUDA, and limits Torch and MKL to three CPU threads.

```bash
bash scripts/bottle-future-events-worker.sh 10065522d301f5d72e331776278aae9f396bf4b9
```

The worker expects the fit audit, physical-state validation archive, pooled
v1 features, exact pilot labels and rollout receipts in their published
server paths. It writes an exit receipt and initializes the independent
metric replay from saved validation scores. The local replay command takes
the run's `readouts` subdirectory.

```bash
python -m cv_final_project.bottle_future_events replay outputs/future-events/readouts
```

The archive includes score arrays, both endpoints' telemetry labels,
membership and bootstrap scene multiplicities. Per-target confusion uses
TN, FP, FN, TP order. Signed ridge scores are not calibrated probabilities.

## Results

The run finished with exit code 0 on Floodcity CPU at 21:08:48 UTC.
PyTorch 2.11.0+cu128 ran with CUDA hidden. The raw run and receipt are at
`~/cv-bottle-future-events-1006552/outputs/future-events` on Floodcity.
The local reporting checkout has a copy under
`outputs/diagnostics/future-events`. The local replay produced the same
summary as the server and matched all five saved membership fields
against the independent physical-study archive. All 12 predictor MSE
replays agreed with their saved audit values. [W&B run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/kj0l1icd)

| Target | Train positive windows / episodes / scenes | Validation positive windows / episodes / scenes |
| --- | ---: | ---: |
| Tipped | 3,505 / 822 / 436 | 194 / 43 / 22 |
| Cabinet support | 10,811 / 1,388 / 491 | 603 / 75 / 27 |

The table uses all 1,429 validation windows and percentages. Forecast
rows average seeds 2026–2028. Per-seed metrics and confusion counts are
in `results.json`. Precision is undefined for the majority control, which
predicts no positives for either target.

| Readout input | Tipped balanced accuracy | Tipped recall / precision | Support balanced accuracy | Support recall / precision |
| --- | ---: | ---: | ---: | ---: |
| Current | 59.65 | 25.77 / 38.46 | 75.82 | 52.24 / 98.44 |
| MLP forecast | 62.88 | 33.85 / 39.82 | 95.87 | 96.57 / 93.58 |
| Guided MLP forecast | 59.54 | 33.85 / 26.81 | 95.65 | 96.19 / 93.50 |
| Transformer forecast | 60.22 | 29.21 / 34.42 | 95.44 | 95.69 / 93.57 |
| CVAE forecast | 62.88 | 34.02 / 39.37 | 95.83 | 96.79 / 93.24 |
| Actual future | 93.33 | 91.75 / 73.86 | 98.11 | 99.00 / 96.29 |
| Current telemetry carried forward | 59.79 | 19.59 / 100.00 | 75.17 | 50.58 / 99.35 |
| Training majority | 50.00 | 0.00 / — | 50.00 | 0.00 / — |

Paired changes below are balanced-accuracy points versus current with
95% scene-bootstrap intervals. All 2,000 draws defined both metrics for
both states.

| Readout input | Tipped change [95% interval] | Support change [95% interval] |
| --- | ---: | ---: |
| MLP forecast | +3.23 [−1.44, +7.80] | +20.05 [+18.17, +21.98] |
| Guided MLP forecast | −0.11 [−4.81, +4.89] | +19.83 [+17.90, +21.77] |
| Transformer forecast | +0.57 [−4.14, +5.50] | +19.63 [+17.57, +21.73] |
| CVAE forecast | +3.23 [−0.84, +7.12] | +20.02 [+18.07, +21.95] |
| Actual future | +33.68 [+29.92, +37.24] | +22.29 [+20.51, +24.16] |

Cabinet support was recoverable from all four forecasts under the fixed
readout. MLP support recall rose by 44.33 points (95% interval +41.42 to
+47.53) while precision fell from 98.44% to 93.58%. The four tipping
balanced-accuracy intervals included zero. Actual footage supported
93.33% tipping balanced accuracy, so the weak forecast scores cannot be
attributed solely to the chosen probe. The current comparison applies
the actual-future probe to current embeddings. A readout trained directly
on current embeddings to predict future states could perform differently.

### Label reconciliation and timing

The [physical study](bottle-physical.md) reported tilt error on 84
windows from 21 episodes labeled fail from a first confirmed terminal
tip in the next two seconds. The endpoint predicate here labels 194
windows across the same 1,429-row cohort. Saved label row, scene, episode
and outcome IDs match the H40 archive exactly, and each telemetry
endpoint equals the H40 origin plus 40 frames. Applying the present
threshold directly to the physical study's saved future rotation
`Rzz` reproduces all 194 positives. They include all 84 terminal-tip
failure windows, 107 additional windows in unrecovered-miss terminal
episodes and three windows in terminal-tip episodes whose origin horizon
was labeled continue. Binary endpoint tipping and terminal tip failures
therefore have different eligibility.

The support proxy is correlated with rollout phase. Positive endpoints are
at median 6.75 s versus 3.75 s for negatives. Ranking by elapsed endpoint
time alone gives 0.864 AUROC. In a post-hoc check using contiguous two-second
bands, current versus three-seed mean MLP balanced accuracy was 50.50%
versus 89.82% at 4–<6 s (200 positives in 464 windows) and 80.10% versus
90.94% at 6–<8 s (283 in 324). Of the 298 windows with absent current support and
present future support, the current embedding
readout identified 16 and the MLP identified 278, 280 and 274 by seed.
This subset identifies a change between two observed endpoints and can
include additional unobserved changes within those two seconds. The
band check is descriptive and coarse. Visual cues to progress and the
success requirement can still contribute to the support result.
