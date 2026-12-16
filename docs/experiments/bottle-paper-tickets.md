# Bottle forecasting paper tickets

This is the active paper queue for the [bottle forecasting backlog](../bottle-forecasting-backlog.md).
All tickets are planned. This document authorizes no execution or held-out
access. Development data scaling is paused. See the
[literature review](../bottle-literature.md) for the basis for the temporal
controls and event timing review. Specialized prediction targets are deferred
pending a separate discussion.

Use the continuous v1 development split of 700 training scenes and 30
validation scenes. Start from the [two-second pilot](bottle-stream-pilot.md)
and [fit audit](bottle-fit-audit.md). The matched validation cohort has 1,429
windows (849 continue, 352 fail, 228 complete) across 150 attempts. Inputs
are the latest 16 Agentview frames at 20 Hz, sampled every 10 frames. Predict
the first terminal event in the next 40 frames, or continue if the full
interval is observed without one. Use the pilot event definitions and preserve
unknown targets and missing exact future endpoints as separate exclusions.

Join evidence by scene, attempt and inclusive endpoint frame. Verify exact
membership against the archived pilot labels and predictions before comparing
methods. For matched classification, report three-way macro-F1, per-class
precision and recall, and paired differences with 95% scene bootstrap intervals
using the same draws across arms and fitted seeds. Report seed variation
separately. Treat reused validation results as exploratory. Put methods,
commands, pinned revisions, sample counts, missing coverage and artifact links
in each ticket's experiment report.

Finish validation analyses and settle the paper comparisons before opening
the fresh held-out cohort. The one-time test is last even though it is P0.

## P0 · PAPER-01 — Zero-shot Qwen3.5 baseline

**Question.** How does a general-purpose video-language model classify the
same two-second targets from current frames alone?

**Inputs and prior coverage.** Use the streaming pilot's validation label
archive and the source videos indexed by the
[continuous v1 cache](bottle-continuous-cache.md). Compare against the
[pilot's majority and elapsed-time controls](bottle-stream-pilot.md), the
fit-audit current-only and predicted-future pipelines, and show the
actual-future diagnostic separately. These reports supply the matched reference
scores. The [Gemini onset review](task3-gemini-onset.md) addresses a separate
task and outcome definition.

**Method and controls.** Run Qwen3.5 0.8B, 2B, 4B, 9B and 27B in BF16 via
server-side vLLM. Pin checkpoint revisions, runtime, chat template, media
processing and decoding settings. Qualify video support, exact 16-frame
delivery in order at 20 Hz, and disabled thinking and tools on non-scored
development clips before locking the setup. Use one task prompt and a fresh
request per window, with identical task description, horizon and label
definitions across sizes. Give the model only the current clip and generic
task text. Exclude timestamps within the rollout, IDs, telemetry, prior
predictions, future frames and example labels. Use deterministic decoding and
constrain output to one of continue, fail or complete where the pinned
backend supports it. Freeze parsing, timeout and transport-retry rules.
Keep invalid or exhausted responses in the full-cohort denominator as
errors and report coverage. A valid-only score may supplement the primary
score. Verify no processor silently subsamples or pads the scored clip.

**Resources.** CPU clip materialization and a bounded validation smoke check,
then 7,145 nominal GPU requests, plus retries under the frozen policy.
Plan memory and tensor parallelism per checkpoint. Qualify the largest
checkpoint's BF16 placement, memory headroom and throughput before booking
the full run. Record latency and throughput separately from accuracy.

**Dependencies and acceptance.** Requires matched RGB availability, a
working vLLM deployment for each size and an immutable evaluation manifest.
Deliver checkpoint and prompt hashes, a per-window response ledger, invalid
and timeout counts, and a five-size table with paired baseline comparisons.
Report any unsupported size as blocked with the observed reason. A Qwen arm
can enter the fresh holdout only if named in its pre-release freeze.

### PAPER-01a · P1 — Single-size latest-frame Qwen control

Predeclare Qwen3.5-4B before scoring any size. Pair the PAPER-01 output from
its 16-frame input with a fresh latest-frame-only inference on the same
1,429 ordered validation windows. Use frame `t` from the exact endpoint and
qualify both input paths on non-scored development clips. Keep the frozen
task prompt, checkpoint, BF16 runtime, image geometry, output constraints,
retry policy and failure denominator. Document differences in modality
wrappers, image tokens and latency. This measures the full input change,
which can include differences in visual preprocessing. Deliver a per-window
paired decision and coverage ledger and the macro-F1 difference with a
scene bootstrap interval. The extra inference budget is one request per
window plus permitted retries.

## P0 · PAPER-02 — Streaming warning lead time versus false alarms

**Question.** At comparable false-alarm rates, how much advance warning do
causal bottle monitors provide?

**Inputs and prior coverage.** Reuse current-only and forecast failure
probabilities, pilot labels and framewise event times. The pilot and
[horizon study](bottle-horizons.md) report window classification and
positive-window subtype recall. The [warning curves](validation-warning-curves.md)
supply an analysis pattern from the separate Task 3 monitor.

**Method and controls.** Replay causal scores in time order on common
eligible trajectories, with one first alert per attempt, a shared 0.5 s
stride and a fixed persistence rule. Predeclare the operating-point rule
and mark the selected validation point for each model on the exploratory
threshold sweep. Count a first alert within 2 s before the terminal event
as timely. Report too-early, late if observable, and missed separately.
Stop replay at the first terminal event. Report false alarms as the fraction
of confirmed successful attempts with a pre-terminal alert. Treat censored
trajectories separately and verify common eligibility and risk time.
Plot timely fraction among all confirmed failures against false-alarm
fraction and report signed lead time in seconds, its distribution, and the
fraction of all failures warned at least 0.5 s and 1 s in advance. Include
support, paired scene uncertainty and missed-alert counts beside any
conditional lead-time summary. The pilot's terminal timestamp can lag
visible onset. If independently reviewed onset times exist for the same
attempts, report onset-relative lead time with coverage. Label actual-future
curves explicitly as noncausal if shown.

**Resources.** CPU replay from saved scores if all required endpoints exist.
Otherwise use fixed-checkpoint CPU scoring on the available development cache
and record any still-missing endpoints.

**Dependencies and acceptance.** Requires time-ordered causal predictions and
event/censor timestamps. Audit traces for a success, a failure, a censored
attempt and an alert at the horizon boundary. Deliver the curve and a
threshold table with attempt and scene denominators. Freeze any operating
point used on the fresh holdout before release. Include measured inference
latency only if measured separately from replay.

### PAPER-02a · Elapsed-time replay and fixed landmarks

Use the training-only elapsed-time lookup from the
[clock diagnostic](bottle-phase-diagnostics.md#p04-results-on-the-same-two-second-validation-windows)
or regenerate it with the documented fit and exact class/endpoint order.
Replay its failure score on the same at-risk timestamps as each visual
monitor. Apply identical first-alert, persistence, horizon, censoring and
threshold-selection rules. Compare timely-warning curves and selected
points at the same validation false-alarm budgets. Before computing
results, fix observation landmarks at the earliest eligible endpoint and
1, 2 and 3 s elapsed from rollout start, using the first scheduled endpoint
at or after each landmark. At each landmark compare classification on the
same still-observable, non-terminal attempts and report class, attempt and
scene support and excluded earlier terminals. Use the same paired scene
resamples for clock and visual contrasts. CPU reuse of saved curves or
lookup tables is sufficient if coverage matches. Deliver per-attempt
alert outcomes and the paired landmark table.

## P0 · PAPER-03 — Qualitative successes, errors and oracle rescues

**Question.** What visible changes distinguish representative causal
successes, missed warnings, false alarms and errors that a true future can
resolve?

**Inputs and prior coverage.** Use validation trajectories and aligned
checkpoint scores from the [fit audit](bottle-fit-audit.md), the
[oracle interpolation study](bottle-oracle-diagnostics.md) and the
[grasp audit](bottle-grasp-audit.md). Aggregate gains and individual
detector reviews already exist. This ticket assembles paired visual evidence
with reproducible selection and counterexamples.

**Method and controls.** Specify error strata and selection rules before
opening the clips. Include correct causal calls, causal misses that the
oracle corrects, errors that persist with the true future, false alarms
and cases where forecast input changes a correct current-only decision to
an error. Build the rescue and degradation strata with the same frozen
oracle head accepting predicted versus actual future. Show standard
pipeline outputs separately if the heads differ. Select a fixed number
per stratum with a seeded rule across distinct scenes and show stratum
sizes and exclusions. Have reviewers identify visible changes and label
ambiguities from footage, initially blind to scores where practical.
Show current footage separately from future evidence, marking both clip
endpoints and any terminal timestamp. Label cases as illustrative and
record disagreements and adjudication.

**Resources.** CPU joins and clip decoding, plus teammate review. Fixed
checkpoint scoring on the development cache if needed.

**Dependencies and acceptance.** Requires matched window keys, score
archives and source video. Deliver a paper-ready panel or contact sheet and
a case manifest with frame indices, event labels, input type, probabilities,
sampling provenance and review notes. Include a counterexample and retain
ambiguous cases in the evidence trail.

### PAPER-03a · Blinded visible onset versus logged confirmation

Before viewing model scores, freeze a seeded validation cohort stratified
by logged event subtype. Include successful recovery clips and cases
flagged by the existing grasp audit as ambiguous. Draw from distinct
scenes where possible. Two reviewers independently inspect frame-indexed
videos with model outputs and confirmation timestamps hidden. Use a
predeclared rubric for the first visible evidence of each subtype, from
contact or unsuccessful lift through tip or visibly off-target placement
where applicable. Record an onset frame or an interval, occlusion or
ambiguity, evidence of later recovery, and cases with no defensible visible
onset. Keep original annotations, report agreement and adjudicate
disagreements before unblinding. Link the signed difference between visible
onset and logged confirmation by subtype and use both timestamps in
PAPER-02 at the same fixed alerts and thresholds. Give onset-relative
coverage and sensitivity to interval endpoints. Keep recoveries separate
from terminal outcomes. Deliver the cohort manifest, rubric, de-identified
review ledger, and paired timing summaries. Budget CPU clip review and
two teammate reviews.

## P1 · PAPER-04 — Embedding prediction error versus classification correctness

**Question.** Does lower future embedding error predict correct event
classification after accounting for outcome and phase? Does the residual
along the oracle's discriminative subspace track decisions more closely
than global MSE?

**Inputs and prior coverage.** The [phase diagnostics](bottle-phase-diagnostics.md)
compare MSE for failure versus completion. The
[oracle diagnostics](bottle-oracle-diagnostics.md) measure residual energy
in the rank-two future subspace. The fit audit compares MSE and guide F1
across epochs. None of those comparisons directly estimates the
window-level error–correctness relationship within outcome and phase.

**Method and controls.** Join saved forecast embeddings or reconstruct them
from locked checkpoints. Use train-standardized per-window future MSE,
paired persistence error and residual error projected into the frozen linear
oracle's future subspace. Compute correctness and true-class margin for the
deployable forecast head and, separately, for a fixed head receiving either
actual or predicted future. Include the actual-future head's rescue indicator.
Predeclare error bins without using correctness and stratify by true class,
elapsed-time band and event lead-time band where defined. Use grouped
uncertainty across scenes and report seed-level estimates or a seed-averaged
contrast with shared scene resamples. Treat correlations as descriptive.

**Resources.** CPU analysis and bounded fixed-checkpoint scoring if
forecasts were not archived.

**Dependencies and acceptance.** Requires exact future targets and compatible
training-only standardization, prediction archives and frozen oracle
weights. Reproduce published aggregate MSE and classification metrics
before joining. Deliver a plot of correctness and margin versus error,
with supports, uncertainty, within-stratum results and limitations.

## P1 · PAPER-05 — Matched-capacity and training-budget control

**Question.** With the same inference capacity and training opportunity,
does a forecast stage improve on direct supervision?

**Inputs and prior coverage.** The [matched Transformer replication](bottle-matched-transformers.md)
already controlled spatial input and inference architecture across three
seeds. Its forecast arm received an additional training stage and classifier
training froze the predictor. The [fit audit](bottle-fit-audit.md) tuned
components under matched per-stage budgets. Reuse the matched replication
as the existing capacity control.

**Method and controls.** Add a training-budget control with the same current
tokens, parameterization, splits, seeds and batch order. Pair forecast-MSE
stage one with a stage-one direct classification backbone trained on current
inputs, then freeze each backbone and train a fresh identical head under a
shared stage-two schedule. Account for the temporary direct head and report
stage-specific trainable parameters, optimizer steps and measured compute.
Compare against the archived end-to-end direct and forecast pipelines.
Predeclare stage-specific losses, data access and validation selection
rules, and use fixed stage lengths for the budget-matched contrast.
Match samples and update counts by stage and disclose remaining compute
and objective differences. Report macro-F1 and paired scene intervals
across seeds 2026–2028.

**Resources.** Small new fits on the existing feature cache. Start from the
prior CPU recipe and size runtime with a development smoke check. No new
video extraction.

**Dependencies and acceptance.** Requires the matched architecture and its
fixed predictions/checkpoints. Verify equal deployed parameter counts and
identical causal inputs, record stage budgets and selection, and report
matched deltas, seed SD and any material compute discrepancy.

### PAPER-05a · P0 — Matched supervised latest-frame control

Extract frame `t` from every matched development window and repeat it
16 times before encoding. Use the same frozen V-JEPA revision, processor,
clip shape, autocast and pooling as for the real 16-frame window. Check
the frame hash and repeat parity on a development sample. Retrain both
current-only heads on identical 33,043 training windows and score the
same 1,429 validation windows at seeds 2026–2028. Match architecture, head
capacity and optimization settings, class weights, initialization, budget
and validation selection rule. Compute each arm's normalizer on its own
training features only. Verify replay against the archived 16-frame arm
where the recipe matches. The primary contrast is paired macro-F1 with
scene intervals. Also report per-class scores and streaming lead time if
the at-risk trajectory coverage matches PAPER-02. This needs a bounded
development GPU extraction pass for repeated-frame embeddings and two
matched sets of small supervised fits. Deliver feature and cohort hashes,
run configs, per-window predictions and the matched comparison table.

## P1 · PAPER-06 — Failure mode breakdown

**Question.** Where do forecast and current-only monitors trade gains and
losses, by terminal subtype, event phase and observable failure timing?

**Inputs and prior coverage.** The [horizon study](bottle-horizons.md) already
reports subtype recall at five horizons. The
[phase diagnostics](bottle-phase-diagnostics.md) compare failure and
completion at matched lead times, and the
[grasp audit](bottle-grasp-audit.md) documents detector ambiguities.

**Method and controls.** Reuse the two-second predictions and first-terminal
event inventory. Separate unrecovered misses, tips, off-target drops and
unstable placements. Count true-fail windows assigned continue versus
complete, and locate false fail calls by true class and telemetry-defined
phase. Compare paired upgrades and regressions between causal arms and
oracle rescues using a fixed readout where the input changes. Add per-attempt
timely warning outcomes from the streaming ticket where supported. Report
window, attempt and scene support and use paired scene resampling. Mark
undefined or sparse cells and report plausible label ambiguities through
the existing review rules. Treat phase or subtype fields as analysis
annotations only.

**Resources.** CPU joins, confusion summaries and optional teammate review
of validation clips.

**Dependencies and acceptance.** Requires stable event-to-window joins
and the streaming replay for per-attempt warning outcomes. Deliver subtype
and phase tables with denominators and uncertainty. Reconcile totals to
the pilot recall counts and distinguish unique attempts from windows and
censored episodes.

## P0 · PAPER-07 — One-time fresh held-out evaluation (last)

**Question.** Do the frozen comparisons reproduce on new scenes after
development decisions are complete?

**Inputs and prior coverage.** The [collection audit](goal2-bottle-scale.md#completed-fresh-held-out-collection)
records 150 fresh scenes (IDs 760–909) and all 750 attempts. The original
30 test scenes were scored in earlier work and remain quarantined.
The [continuous v1 cache](bottle-continuous-cache.md) covers development
only. The new cohort still needs a streaming endpoint/label manifest and
matching current and exact-future feature extraction for the frozen arms.

**Release gates.** Complete validation-only work first. On development
data, qualify the extraction, end-to-end scoring and reporting recipe.
Seal a versioned evaluation plan with code and dependency versions,
data membership and source artifact hashes, encoder and checkpoint hashes,
preprocessing and clip membership rules, event and censoring logic,
normalizers, predictors, classifiers, seeds, primary metric, planned
contrasts, uncertainty procedure and any warning thresholds. Include any
selected Qwen checkpoint, prompt and decoding details. Obtain explicit
release authorization for this specific 150-scene cohort after the freeze
and before any inspection, extraction or scoring. Keep the old test
partition sealed throughout.

**Method and controls.** After release, apply the frozen event rules and
materialize only missing RGB and feature inputs needed by the fixed
comparisons. Validate held-out scene membership, five attempts per scene,
disjoint development membership, hashes and exact endpoint parity. Use the
frozen V-JEPA encoder and pooling pipeline for current and actual-future
arms. Report scored counts, unknown targets and missing future coverage by
class where known, with a matched primary table for training-majority,
elapsed-time, current-only, capacity-matched direct, predicted future
and actual-future oracle. Show the oracle as an access-to-future diagnostic.
Include Qwen and warning results only as specified by the freeze. Run
explicitly predeclared causal-only coverage checks on a broader eligible set
if exact futures are missing. The primary contrast is predicted future versus
its frozen matched direct comparator. Report paired uncertainty for it and
the oracle-versus-current comparison, plus per-seed results for frozen fits.
Apply no tuning, checkpoint reselection or threshold changes after release.

**Resources.** One bounded GPU feature extraction pass and CPU scoring
for cached models. Optional fixed Qwen inference only if frozen and
authorized. Size disk and GPU time from development-only throughput and
clip counts. No new rollout collection or development-cache expansion.

**Dependencies and acceptance.** Requires all validation decisions, a
reproducible freeze and explicit release. Score the fixed plan once. Save
the evaluation manifest, artifact hashes, exact commands, per-window and
per-episode predictions, and paper-ready results with coverage and
scene-level uncertainty. If extraction or scoring fails, record the
failure and resume the identical frozen plan only as needed to complete
the registered score. Any changed scientific comparison requires separate
authorization and cannot serve as this confirmatory test.
