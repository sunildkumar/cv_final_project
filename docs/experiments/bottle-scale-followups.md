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
| H2 matched data ablation | Horizons specialist | Accepted B-scale cache and labels | Frozen plan under review |
| H3 larger balanced predictor | Horizons specialist | Accepted B-scale cache and labels, verified H2 controls | Frozen plan under review |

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

## H2 and H3 frozen execution plan for review

The horizons agent owns H2 and H3 implementation and verification. C2c is
complete. Production fitting remains gated on B-scale acceptance and review
of this plan. Implement and qualify the reader on CPU on synthetic data
while collection proceeds. Update the manifest paths and exact software and
data digests on release without revising model settings from observed
validation results.

### Data and eligibility

Use the B-scale global FP32 pooled representation, with 16-frame windows,
10-frame stride at 20 Hz and a 40-frame future offset. Verify the published
release index and candidate-event file by their published SHA-256 hashes,
then verify the global payload against its index. Verify the exact
development split and legacy scene membership against the B-scale audit.
Generate labels with the existing `build_labels` rule and preserve row
identities including source episode ID, origin endpoint, future endpoint,
scene, split, and class. A window must precede its terminal event, have a
known three-way target and have the matched future clip for every arm.
The 700-scene training condition contains exactly the legacy training
windows that pass these rules in the accepted release. Replay their
membership against the old cohort by episode and endpoint. The larger
training condition uses all 3,000 accepted training scenes. Compare
all fits on identical accepted validation rows from all 300 scenes.
Record match coverage, unknown or missing future, and class and terminal
supports overall and for legacy and added cohorts. Require both training
conditions and each reported validation subset to contain all three classes.
The older held-out test scenes remain sealed.

### Fixed models and training

Use seeds 2026, 2027 and 2028 with fixed independent initialization, batch
order and dropout per component. Use AdamW at 0.0003, batch 256, FP32 and
training current population moments to standardize both timestamps.
Normalize separately within each training size. Use fixed final epochs,
without outer-validation tuning. Fit the residual MLP predictor with
unweighted embedding MSE, and weight classification cross entropy by
inverse class counts from the corresponding training condition. Head
training uses in-sample predictions from the frozen full-fit predictor.
The oracle sees true futures. The duplicate-current control sees the
same current embedding in both slots. Forecast inference sees only vision
embeddings from the current clip.

| Component | Architecture | Dropout / weight decay | Epochs |
| --- | --- | --- | ---: |
| Reference residual predictor | One 512-unit GELU layer and linear residual output. | 0.10 / 0.01 | 15 |
| Larger residual predictor | Three 768-unit GELU layers and linear residual output. | 0.10 / 0.01 | 15 |
| Reference paired head | One 128-unit GELU layer. | 0.35 / 0.10 | 19 |
| Larger paired head | Two 256-unit GELU layers. | 0.35 / 0.10 | 19 |
| Larger direct current baseline | Two 416-unit GELU layers. Inputs are a single global current embedding. | 0.35 / 0.10 | 19 |

H2 trains the reference predictor and the three reference paired heads
independently at each training size and seed. The paired heads classify
duplicate current, current plus forecast and current plus actual future.
This compares fixed epoch schedules, so the larger training subset gets
more optimizer updates. H3 reuses the accepted 3,000-scene H2 reference
runs and trains the larger predictor, its forecast head, its matched
duplicate-current head and the larger direct current baseline. The direct
width of 416 is chosen to approximate the larger paired head's parameter
count, while avoiding duplicated inputs. Report exact parameter counts,
update counts, elapsed wall time and measured peak memory. The H3
larger-vs-reference forecast comparison jointly changes predictor and head
capacity. The within-profile duplicate-current contrast, and differences
of those contrasts, help interpret downstream capacity changes.

### Metrics, controls and acceptance

Primary endpoint is window macro-F1 on the full common 300-scene
validation cohort. Report balanced accuracy, failure precision and recall,
class counts, per-seed variation, and results for old and added
validation scenes. Preserve train and validation epoch curves, inverse
frequency loss, and raw per-row validation probabilities. Report
standardized embedding MSE per coordinate against copy-current, with
normalization fitted within each condition. Also score MSE per raw
embedding coordinate for a common-scale H2 comparison. Record fixed final
checkpoints and nonfinite or incomplete outcomes with their run receipts.

H2 paired contrasts compare 3,000 versus 700 training scenes separately
for each arm, and compare forecast minus duplicate current within each
training condition. H3 paired contrasts compare larger versus reference
forecast, each forecast versus its matching duplicate-current control,
the large forecast versus larger direct current, and the change in the
forecast-minus-duplicate-current contrast. Compute 95% percentile
intervals using 2,000 whole-scene bootstrap draws with seed 2026, sharing
each draw across arms and seeds. Use equal seed averages of per-seed
scores. Replay results from the probability archives and verify exact
validation membership across all fits before reporting comparisons.
These comparisons use development data, correlated windows and an
exploratory family of contrasts.

### Qualification and dispatch

Before fitting, a clean pinned checkout verifies the accepted cache
digests, both training memberships and the common validation membership.
Pin the locked training environment, file hashes, admitted device and
independent output directory for each condition and seed. Run one
representative batch forward, backward and optimizer update per component
using the actual training cohort and intended device, then one validation
pass and an output replay. Record finiteness, parameter updates, memory,
source and data provenance in a receipt. Only dispatch a full fit after
the qualification and exact resource plan are reviewed. Use discrete
condition-by-seed jobs so an unsuccessful job can be diagnosed and retried
without mixing output archives. Configure each W&B run with the
`cv-final-project` entity, exact source, settings, input hashes and seed.
