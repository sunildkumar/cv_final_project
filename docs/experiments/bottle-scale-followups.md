# Expanded bottle stream follow-up tickets

The expanded development release and its source identities are defined by the
[Scale3 collection protocol](bottle-scale3.md). All three tickets use development
data only. The 300-scene assessment set consists of the 30 legacy validation
scenes and 270 additional validation scenes assigned before collection. Report
coverage and results for these two subsets as context, with the full 300-scene
set as the primary assessment.

| Ticket | Owner | Dependency | State |
| --- | --- | --- | --- |
| B-scale expanded cache and labels | Scale3 specialist | Sealed Scale3 collection and verified published development index | Queued |
| H2 matched data ablation | Horizons specialist | Accepted B-scale cache and labels, then completion of C2c | Queued |
| H3 larger balanced predictor | Horizons specialist | Accepted B-scale cache and labels, then completion of C2c and verified H2 controls | Queued |

The queue records the approved research scope. Each worker still needs a reviewed
execution plan tied to its exact source, inputs, resources and settings before
launch.

## B-scale. Expanded raw cache, pooled parity and label alignment

Bind the exact 3,000 training and 300 validation scene lists, every five-attempt
group, and source video hashes to the published Scale3 development index. Use
the verified existing v1 token rows first, with reuse allowed only when the
episode, source video SHA-256, clip endpoint, 16-frame sampling, encoder
revision, output geometry and token integrity all agree. Encode missing
development clips using the pinned v1 encoder and preprocessing. Keep raw
time-major tokens and materialize the matching global and 4×4 pooled views.

Audit exact reuse, expected and actual raw coverage, raw and pooled hashes,
and agreement of independently pooled sampled raw rows with both pooled
representations. Preserve split and scene identity in every row mapping.
Align telemetry, event confirmation and terminal windows with the exact
20 Hz clip endpoints, using the frozen event rule and 40-frame forecast
horizon from the [stream pilot](bottle-stream-pilot.md). Audit clip availability,
class prevalence, terminal subtype and missingness by split and legacy/new
cohort. Reproduce aligned labels for legacy rows where the existing cohort
defines the same eligibility. Account explicitly for any missing data, boundary
disagreements or integrity failures before releasing a fit-ready version.
Publish the new manifest, split, cache and labels digests and record reuse and
new-encoding counts. Acceptance of these checks releases H2 and H3 for plan
review.

## H2. Matched development-data ablation

Compare the exact 700 legacy training scenes with all 3,000 expanded training
scenes using the B-scale cache and identical matched windows across all 300
validation scenes. Use the same two-second predictor architecture, classifier
architecture, embeddings, horizon, sampling and label rule in both conditions.
Include a matched duplicate-current control, a predicted-future arm and a true
future oracle with the same paired-head architecture. Derive stats and class
weights separately from the corresponding training membership. Fix seeds,
optimizer, learning rates, batch size, epoch budget, checkpoint selection,
normalization and scoring before fitting. Record windows, update counts and
actual wall time per condition. With fixed epochs, more scenes can also mean
more optimizer updates.

Report embedding MSE against copy-current persistence with the training-derived
normalization and disclose any differences in scale. Compare downstream window
macro-F1 and report balanced accuracy, failure precision and recall and class
support on the common validation set. Save train and validation curves, per-seed
validation probabilities and paired scene-bootstrap contrasts. The H2 controls
are accepted only when exact validation row and scene alignment is verified
across sample sizes, arms and seeds and saved scores reproduce from probabilities.

## H3. Larger width and depth with a balanced predictor

Use the same expanded training and assessment membership, fixed two-second
horizon and representation as H2. Compare a reference predictor with one
larger variant that increases width and depth together. Freeze how the
increase is allocated across both dimensions along with common normalization,
optimizer, loss and seeds. Train the predictor with unweighted embedding MSE.
Apply training-derived class weights only to the classification loss. Include
a duplicate-current classifier matched to each forecast head and a larger direct
current-only baseline. Give the classification models the same class weights
and fit budget. Keep natural validation prevalence. Record parameter counts
and compute so that larger models and differences in fitting cost can be
interpreted from measured evidence.

Measure train and validation embedding MSE and downstream event loss and
macro-F1 over the fixed fit. Retain the train and validation curves and the
final checkpoint from the prespecified selection rule. Report final embedding
error, event metrics, class support, per-seed variation and paired
scene-bootstrap changes versus the reference and matched current control.
Treat incomplete or nonfinite runs as evidence about the attempted profile.
Get independent review of the frozen width and depth scaling rule, data and capacity controls
before dispatch.
