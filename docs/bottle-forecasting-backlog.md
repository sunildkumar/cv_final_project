# Continuous event forecasting for LIBERO bottle placement

Can a model watching a robot place a wine bottle anticipate failure or completion?
We want to answer three questions in order.

1. How much does **seeing the actual future** help compared with seeing only the current clip?
2. How much of that benefit survives when a model **predicts the future embedding**?
3. Can **task-aware supervision** help the predictor preserve the information needed to distinguish outcomes?

This backlog covers proposed work under the streaming protocol. Earlier experiments
selected clips relative to a known release and classified placement stability.
They answer a narrower question and do not count as completed streaming experiments.

## Paper priorities

The [paper tickets](experiments/bottle-paper-tickets.md) now set the work
priority. Development data scaling is paused. The fresh 150-scene held-out
evaluation is last, after validation work, a frozen evaluation plan and
explicit release. The ticket list covers planning only. See the
[literature review](bottle-literature.md) for the rationale for the approved
temporal controls and visible-onset review.

## Earlier tickets and queue

| Ticket | Status and owner | Scope and acceptance checks |
| --- | --- | --- |
| F2 result reporting | Complete. Horizons agent. | Replay the three saved CPU probability archives on identical H40 validation windows. Verify unit-mean weights and their exact permutations, and publish per-seed F1, both paired scene intervals, reconstruction metrics and W&B links. |
| E6 predictor transfer | Complete. Physical agent and root. | Monitor the qualified CPU V-JEPA comparison through completion. Confirm released mask slot 0, native-forward parity, frozen state, matched validation membership and recorded results for random, frozen and fine-tuned arms before closing. |
| Scale3 monitoring | Paused in the paper queue. | Reconcile worker receipts and completed parts against the fixed development plan. Require the validated sealed merge with 3,000 training and 300 validation scenes and five attempts per scene before closing collection. |
| [C2c future tipping and support probes](experiments/bottle-future-events.md) | Complete. Horizons agent. | Held fixed the readouts and validation rows. All four forecasts improved cabinet-support balanced accuracy by about 20 points. Tipping balanced-accuracy intervals included zero. |
| I8 single-rollout embedding trajectory | Completed. Trajectory agent. | Select one eligible validation video before projection. Fit a common PCA on training currents only. Plot past, current, matched actual futures and matched predicted futures with time direction, and verify video, checkpoint, endpoints and projection. |
| [C1b broader trajectory diagnostics](experiments/bottle-trajectory-cohort.md) | Complete. Trajectory agent. | Compare time-matched within- and between-scene distances and visualize the fixed cohort of 22 successful scenes and five tip failures. |
| [P0.1 oracle interpolation](experiments/bottle-oracle-diagnostics.md#p01-results) | Complete. Trajectory agent. | Replay the frozen paired teacher along MLP and copy-current blends and compare paired scene intervals. |
| [P0.2 residual geometry](experiments/bottle-oracle-diagnostics.md#p02-results) | Complete. Trajectory agent. | Replay the F2 linear oracle and compare residual energy and MSE in its rank-two future subspace against persistence and coordinate permutations. |
| [P0.3 failure-specific embedding error](experiments/bottle-phase-diagnostics.md#p03-results-on-the-two-second-validation-windows) | Complete. Phase diagnostics agent. | Compare the three frozen MLP forecasts and persistence on lead-time-matched failure and completion windows. The MLP error gap was +0.231 standardized MSE and persisted in the narrower elapsed-time overlap. |
| [P0.4 elapsed-time-only event classification](experiments/bottle-phase-diagnostics.md#p04-results-on-the-same-two-second-validation-windows) | Complete. Phase diagnostics agent. | Fit a training-only clock lookup. It reached 61.19% validation macro-F1 versus 24.85% for majority and 78.91% for the current embedding head. |
| Weighted/pretrained PR preparation and verification | In progress. Horizons agent owns the draft and F2 evidence. Physical and trajectory agents own their experiment reports. | Commit scoped ticket records first. Replay F2 summaries, record test evidence and failures in the per-PR Agent Log, and open a draft against the diagnostics branch with exact source, data, headline results and artifact links. E6 transfer evidence is now available. |

## Progress on December 15, 2026

- [x] [Fit audit](experiments/bottle-fit-audit.md) · Three seeds, 30 validation scenes. Current 78.91%, best forecast 79.49%, true future 93.77% macro-F1. Neither guidance nor cross-fitting showed a clear gain.

- [x] [Horizon and failure subtype comparisons](experiments/bottle-horizons.md) · No clear forecast gain at any of five horizons. Miss recall improved at two seconds with lower overall failure precision.
- [x] [Frozen physical probes](experiments/bottle-physical.md) · Future position recovery improved substantially. Tilt remained difficult.
- [x] [Spatial outputs](experiments/bottle-spatial.md) · Predicted grid +0.87 F1 points over duplicate current, interval −0.31 to +2.05.
- [ ] [Expanded development data](experiments/bottle-scale3.md) · Paused. If resumed, verify 3,000 training and 300 validation scenes before new fits.

**Matched spatial comparison complete.** The two-second forecast advantage did not hold consistently across seeds.
Use the first confirmed pre-release miss without a later lift. The held-out test scenes remain sealed.

- [x] [Pilot on cached features](experiments/bottle-cache-pilot.md) · Six probes on 7,309 training and 1,485 validation windows. For the MLP, validation bottle error was 3.57 cm with global pooling, 3.31 cm with a 4×4 grid and 3.08 cm with attention. Keep the raw tokens so pooling can change.
- [x] [Grasp detector and review queue](experiments/bottle-grasp-audit.md) · Sunil reviewed 3 of 30 clips. The [15 cm detector comparison](experiments/bottle-continuous-cache.md#human-review) matches the three observed sequences. The 10 cm detector missed one attempt.
- [x] [Expanded event inventory](experiments/bottle-continuous-cache.md#candidate-events) · The 15 cm detector flagged three misses in only 40 of 2,030 missed-lift rollouts. One additional rollout (scene 693, attempt 4) recovered after three flags and finished upright.
- [x] [Raw extraction and receipt audit](experiments/bottle-continuous-cache.md) · All 3,500 training and 150 validation rollouts are present. Reused 38,834 clips and encoded 49,729. All ten workers exited successfully. All 73 sampled reused rows matched bitwise.
- [x] [Cache ready](experiments/bottle-continuous-cache.md#published-artifacts) · Verified all raw file hashes, both pooled file hashes, all row mappings and pair counts at five horizons. Checked both reductions against raw tokens on 12 clips.
- [x] [Two-second pilot](experiments/bottle-stream-pilot.md) · D1/D2/D4/D6/D7 complete on 33,043 training and 1,429 validation windows. Validation macro-F1 was 80.6% for current and 94.0% for current plus true future.
- [x] [Predicted futures](experiments/bottle-stream-forecasts.md) · The spatial Transformer reached 82.09% validation macro-F1. The 1.50-point gain over current only has a paired 95% interval of −0.15 to +3.25 points.
- [x] [Matched Transformer replication](experiments/bottle-matched-transformers.md) · Mean validation macro-F1 over seeds 2026–2028 was 81.39% direct and 81.00% forecast. Paired difference −0.39 points (95% interval −1.95 to +1.21).

## Prediction rule

At each observation time `t`, encode the latest 16 frames (0.8 s at 20 Hz).
Predict the embedding of the clip ending at `t + H`. Feed the current and predicted
embeddings to **one classifier shared across all observation times** for that
model and horizon. The classifier never needs to know when release will occur.

| Target | What happens in (t, t + H] |
| --- | --- |
| Continue | No terminal event occurs and the full interval is observed. |
| Fail | The first terminal event is a failure. |
| Complete | The first terminal event is a confirmed stable placement. |

For example, with a 2 s horizon and completion at 6.5 s, an observation at 4 s
gets **continue** and one at 5 s gets **complete**. Stop sampling at the terminal
event. If footage ends early without a confirmed event, leave the target unknown.
A known event can establish the label even when the actual future clip is missing.
Track that case separately for oracle comparisons.

## Earlier execution order

**Evaluate the existing cache before encoding any more video.** Start with the
2 s pairs already available in training and validation scenes. Align cached
frames with telemetry and check coverage of missed grasps, successful lifts
and unstable placements. Label review can proceed in parallel.

Fit simple probes on training scenes and measure bottle pose, grasp and tipping
on held-out validation scenes. Compare pooled features with raw tokens where
available, using the same clips and simple constant or majority baselines.
Once labels are ready, compare current-only and actual-future classifiers on
matched cached windows. Report missing coverage and uncertainty alongside scores.

Record which features preserve useful physical or event information and where
they fail. Reuse those features and encode only missing windows. If the evidence
is weak, check alignment and pooling first, then pilot any alternative encoder
on a small matched subset before committing to a full pass.

| Phase | Work | Decision |
| --- | --- | --- |
| P0 · Existing embeddings | C1–C2, cached C3, B4, A, cached D4/D6/D7 | Which representation is worth extending, and what coverage is missing? |
| P1 · Targeted expansion | B, selected C3, D | Fill justified gaps and repeat the baseline and oracle comparison on the streaming windows. |
| P2 · Forecasts | E1–E5, G1–G2 | Which predictors preserve that signal? |
| P3 · Supervision | F | Does guiding the predictor help beyond distilling a classifier directly? |
| P4 · Validation | H, I | Which effects hold across horizons, scenes and seeds? |
| Stretch | E6–E8, remaining C and G variants | Pursue alternatives where earlier evidence warrants them. |

Start with H = 2 s. Collect evaluation artifacts throughout. Before each fit,
record data and cache versions, scene splits, baselines, metrics, seeds, budget,
stopping rule and validation checkpoint selection. Reserve fresh test scenes
for fixed comparisons. The backlog does not authorize runs.

## A. Dataset and task definition

- [x] A1. Include all development rollouts, including missed grasps, tips, off-target drops and unstable placements. Retain failure subtypes for analysis.
- [x] A2. Detect distinct closing attempts near the bottle using gripper commands, opening, contact and lift. Reset the miss count on a confirmed lift.
- [ ] A3. Compare three consecutive misses, the first unrecovered miss and timeout. Measure later recoveries and inspect cases with no attempt. Decide how to handle time limits before fitting.
- [ ] A4. Review 30–50 annotated videos covering detections, recoveries, ambiguous cases and suspected misses. Record disagreements.
- [x] A5. Freeze terminal event definitions, confirmation times and tie handling. Generate the three targets above, allowing recovery before a terminal event.
- [x] A6. Use the same H for the future clip endpoint and the classification window.
- [ ] A7. Keep all attempts from a scene in one split. Audit class frequencies, temporal shortcuts and leakage from release or episode length.
- [x] A8. Count missing future clips by outcome and horizon. Compare oracle and baseline on identical eligible windows and report full streaming coverage separately.

## B. Embedding infrastructure

- [x] B1. After P0, organize verified clips chronologically and encode only the gaps needed for the selected representation and horizons.
- [x] B2. Support configurable observation stride and exact horizon offsets. Flag overlapping current and future clips. The raw cache supports multiples of 10 frames. At H = 0.5 s, six frames overlap.
- [x] B3. Preserve raw spatiotemporal tokens and pooled embeddings.
- [x] B4. Align frame indices with simulator telemetry and candidate event annotations. Final labels depend on A5.
- [ ] B5. Build trajectory loaders with causal inputs, terminal masks and explicit missing-target handling.
- [ ] [B-scale. Expanded raw cache, pooled parity and label alignment](experiments/bottle-scale-followups.md#b-scale-expanded-raw-cache-pooled-parity-and-label-alignment). Queued after the sealed Scale3 development release.

## C. Representation quality

- [x] C1a. Measure raw and train-centered cosine similarity (0.995 and 0.583), other-scene control (0.024 centered), variance and effective dimensionality on the cached pilot.
- [x] [C1b. Compare within- and between-trajectory distances by outcome](experiments/bottle-trajectory-cohort.md). Time-matched within-rollout distances were smaller in both groups. The cross-outcome contrasts remained unresolved.
- [x] C2a. Probe bottle position and orientation, gripper position and opening, grasp, tipping and cabinet support on real current embeddings.
- [x] C2b. Probe future bottle pose, gripper position, opening and grasp on real and predicted global embeddings.
- [x] [C2c. Probe future tipping and cabinet support](experiments/bottle-future-events.md). Completed fixed-readout comparison and reconciled endpoint tilt with terminal tips.
- [x] C3a. Compare V-JEPA 2 mean pooling, 4×4 grids and learned attention pooling with linear and MLP readouts.
- [ ] C3b. Compare raw-token Transformers and embedding differences. Consider DINOv2/DINOv3 image features and fine-tuned V-JEPA 2 if probes expose limitations.

## D. Classification baselines and oracle

| ID | Approach | Input |
| --- | --- | --- |
| D1 | Majority class | Training class frequencies |
| D2 | Temporal shortcut check | Elapsed time only |
| D3 | Single-frame classifier | Latest image embedding |
| D4 | Current-only MLP | Current pooled embedding |
| D5 | Direct Transformer | Raw current tokens |
| D6 | Persistence control | Current embedding twice |
| D7 | Ground-truth (GT) oracle | Current and actual future embeddings |
| D8 | Future-only oracle | Actual future embedding |

Match classifier capacity and training budget where possible. D6 and D7 isolate
the effect of substituting the true future in the same input shape. D7 and D8
require future footage and serve only as diagnostics.

## E. Future embedding predictors

- [x] E1. Copy the current embedding unchanged.
- [x] E2. Predict a residual with an MLP over the pooled current embedding.
- [x] E3a. Predict a global future from current global and 4×4 spatial tokens with a Transformer.
- [ ] E3b. Predict a pooled future embedding from raw current tokens with a Transformer.
- [x] E4a. Forecast all 16 pooled spatial cells with matched downstream classifiers.
- [ ] E4b. Predict the full future token grid with a token-to-token Transformer.
- [x] E5a. Average 16 prior samples from a conditional variational autoencoder (CVAE) using only current information at inference.
- [ ] E5b. Compare mean embeddings, mean class probabilities and distribution statistics.
- [x] E6. [Adapt the pretrained JEPA predictor](experiments/bottle-jepa.md) to two-second forecasts. Fine-tuned validation MSE 0.479 versus 0.519 from scratch, with a +0.14-point macro-F1 difference (95% paired interval −1.39 to +1.52).
- [ ] E7. Propagate Transformer memory tokens between clips.
- [ ] E8. Propagate a gated recurrent unit (GRU) hidden state between clips.

## F. Task-aware embedding prediction

- [x] F1. Establish standard embedding mean squared error (MSE).
- [x] F2. [Weight feature errors by the linear oracle's future-feature importance](experiments/bottle-weighted.md). Three paired seeds. Weighted gained 0.32 macro-F1 points over uniform and 0.07 over shuffled, with the shuffled comparison interval spanning zero.
- [x] F3. Add KL divergence between frozen oracle predictions using actual versus predicted future features. Allow gradients through the predicted input.
- [ ] F4. Match intermediate activations of a multilayer oracle.
- [ ] F5. Add auxiliary prediction of future physical state from simulator labels.
- [ ] F6. Combine reconstruction, oracle distillation and physical supervision.
- [ ] F7. Distill a current-only classifier directly to isolate the contribution of explicit embedding prediction.

Train teachers on training scenes only. Check for over-specialization to the
teacher with independent downstream classifiers and physical probes.

## G. Downstream training strategy

- [x] G1. Freeze the predictor and fit a new classifier.
- [x] G2. Substitute predicted futures into the frozen GT classifier.
- [ ] G3. Fit the classifier, then jointly fine-tune both stages.
- [ ] G4. Optimize classification and forecasting jointly from initialization.
- [ ] G5. Compare current plus predicted future against predicted future alone.

## H. Scaling and ablations

- [x] H1. Compare aligned horizons of 0.5, 1, 2, 3 and 4 s. The 0.5 s setting shares 6 of 16 frames between clips at 20 Hz.
- [ ] [H2. Matched development-data ablation](experiments/bottle-scale-followups.md#h2-matched-development-data-ablation). Compare 700 and 3,000 training scenes on the same 300 validation scenes.
- [ ] [H3. Larger width and depth with a balanced predictor](experiments/bottle-scale-followups.md#h3-larger-width-and-depth-with-a-balanced-predictor). Compare the larger predictor with matched controls on the expanded development release.
- [ ] H4. Vary observation clip duration.
- [ ] H5. Test historical context and propagated state.
- [ ] H6. Sweep auxiliary loss weights.
- [ ] H7. Compare class-balanced sampling and weighted loss. Keep evaluation prevalence natural.
- [ ] H8. Check regularization and training duration against validation curves.
- [x] H9. Replicate the global, direct spatial and forecast spatial comparisons across three seeds at 2 s.

## I. Evaluation and visualization

- [x] I1. Use macro-F1 as the proposed primary metric and report balanced accuracy.
- [x] I2. Report class counts, per-class precision and recall, and confusion matrices.
- [ ] I3. Measure warning time before failure alongside the fraction of failures warned about.
- [ ] I4. Measure false alarms per rollout with a fixed rule for repeated alerts.
- [x] I5. Break down results by failure mode, including missed grasps.
- [x] I6. Plot performance against forecast horizon with coverage and class prevalence.
- [x] I7. Inspect training and validation curves for underfitting and overfitting.
- [x] I8. [Visualize one validation trajectory with training-only PCA](experiments/bottle-trajectory.md). Scene 0000 attempt 4, 11 matched forecasts.
- [ ] I9. Render streaming examples with class probabilities, warning times and confirmed events.
- [x] I10. Bootstrap paired differences by scene to keep related rollouts and windows together.
