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

### B-scale execution and handoff

This execution plan is pending review and exact Scale3 input digests.
Use a separate clean checkout for encoding and publication. Leave the
active Scale3 producer checkout at its pinned revision. The shared output
must be on the same filesystem as the immutable v1 cache for read-only token
aliases. Use the existing locked `encoder-cu128` environment and the v1
encoder revision, deterministic clip grid, BF16 execution and batch size of
four. Worker admission uses the existing shared and local GPU locks.
Qualification replays four legacy clips and applies the v1 admission bounds.
Production does not start until the sealed data plan and successful device
proofs have been reviewed.

The planner binds the exact published development index hash and the
existing v1 raw index pin. It verifies all 3,650 matching episode identities
before creating the expanded plan. The plan binds one clean source
revision and rejects any video hash shared by training and validation.
Before GPU admission, verify the shared filesystem, legacy array inode,
size and modification timestamp, and video and raw array hashes. The
plan checks free bytes against the exact missing raw plus full pooled
payload and a five-percent reserve of at least 1 GiB. It also checks a
conservative inode budget and records both capacity observations.
Publications rehash the immutable legacy arrays before creating aliases
inside the expanded loader namespace. Readers map these aliases
read-only, and no code changes the legacy arrays or their permissions. It encodes the
12,850 added videos. An incomplete episode directory is kept for diagnosis. The plan reports
the exact projected additional bytes.
Using the legacy average clip count, the initial estimates are about
1.19 TiB of additional raw tokens and 26 GiB of pooled arrays. Confirm the
exact projection and live shared storage before admitting encoding workers.

Set `stage` to a new shared directory, `collection` to the released Scale3
development index, `collection_sha` to its independently verified digest
and `v1` to the released continuous cache directory.

```bash
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=''
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-encoder-parallel-cu128"
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
run() { "$uv" run --project encoder-cu128 --locked --no-sync python -u "$@"; }
run -m cv_final_project.video.bottle_scale3_cache plan "$stage" "$collection_sha" \
    --index "$collection" --legacy "$v1/index.json"
plan_sha=$(sha256sum "$stage/plan.json" | cut -d' ' -f1)
source=$(git rev-parse HEAD)
```

Run the following in a detached session on each admitted device, with
`gpu` its physical index and `uuid` its UUID. After checking the successful
exit and proof, set `proof` to the qualification directory and write the
same approval gate used by the v1 cache.

```bash
scripts/bottle-scale3-cache-worker.sh "$stage" "$plan_sha" "$source" "$gpu" "$uuid" qualify
test ! -e "$stage/$uuid.approved.json"
printf '{"run":"%s","sha256":"%s"}\n' "$(basename "$proof")" \
    "$(sha256sum "$proof/qualification.json" | cut -d' ' -f1)" > "$stage/$uuid.approved.json"
scripts/bottle-scale3-cache-worker.sh "$stage" "$plan_sha" "$source" "$gpu" "$uuid" build
```

If a build exits early, keep its original logs and receipts. From the
original worker host, run the following with its build directory name.
The reconciliation command verifies boot and process start identity,
checks live occupancy and UUID, and holds both official locks during
recovery. It retains receipts whose payloads pass the complete hash and
shape audit, archives only incomplete or invalid claims under
`failed-claims/`, and binds accepted work to the original source and
start and finish evidence. A new build claims only the now-unclaimed
episodes. Each worker prepares the owner receipt before it atomically
renames the claim directory into the queue under the shared claim lock.
A hard interruption before publication can leave staging evidence under
`pending-claims/` but cannot block the final episode. A malformed final
claim blocks reconciliation and requires inspection after builders exit.
The recovery command preserves existing failure metadata across retries.
A failed wrapper's valid artifacts remain eligible only with the recorded
reconciliation proof.

```bash
run -m cv_final_project.video.bottle_scale3_cache reconcile "$stage" "$plan_sha" --run "$failed_run"
```

After complete episode coverage and lease reconciliation, publish and verify
the release in order. The raw index publication hashes new and legacy
payloads. Pooled derivation also verifies hashes on every raw input, and
the alignment audit independently compares both pooled views with direct
FP64 averaging on first and last rows from three episodes per split and
cohort. The allowed numerical difference is `atol=1e-5, rtol=1e-5`.
The alignment audit replays recorded collection telemetry, re-derives
legacy candidate events, and compares legacy targets and future availability
exactly by episode and end frame.

```bash
run -m cv_final_project.video.bottle_scale3_cache publish "$stage" "$plan_sha"
raw_sha=$(sha256sum "$stage/index.json" | cut -d' ' -f1)
run -m cv_final_project.bottle_raw_derive --raw-index "$stage/index.json" \
    --raw-index-sha256 "$raw_sha" --output "$stage/pooled" --workers 8
run -m cv_final_project.bottle_scale3_alignment "$stage" "$v1/pooled/index.json" \
    "$HOME/cv-bottle-raw-events/outputs/events.json"
```

Consumers load `pooled/index.json` and `alignment/events.json` with the
existing schema. `alignment/labels-h40.npz` contains `current`, `future`,
`target`, `train`, `scene`, `end` and `episode` arrays. The `episode` index
addresses the pooled episode list. `current` and `future` index both pooled
arrays. A future row index of −1 marks an unavailable clip, and a target of
−1 marks an unknown outcome. The `alignment/audit.json` release receipt
binds the exact files, split and cohort coverage, outcomes, and terminal
subtypes. Select the H2 legacy training cohort from the exact v1 episode
register bound by the plan. Both training conditions use the same expanded
validation episodes and matched windows.

From an approved clean checkout on the named host, set the shell variables
to the reviewed source, accepted artifact paths and digests, and admitted
device. First obtain the condition-and-seed qualification receipt.

```bash
bash scripts/bottle-scale-followups-worker.sh "$stage" "$release" "$source" "$host" "$gpu" "$uuid" \
    "$condition" "$seed" qualify "$index_sha256" "$events_sha256" "$labels_sha256" "$audit_sha256" none none
```

Review `$stage/$condition-seed$seed-qualification/qualified.json` and the
corresponding `receipts/$condition-seed$seed-qualify` records. The proof
must show each component changed model parameters, produced finite
validation scores and fit within the admitted device budget. After review,
pin the proof hash and dispatch that matching condition and seed.

```bash
proof=$(sha256sum "$stage/$condition-seed$seed-qualification/qualified.json" | cut -d' ' -f1)
bash scripts/bottle-scale-followups-worker.sh "$stage" "$release" "$source" "$host" "$gpu" "$uuid" \
    "$condition" "$seed" fit "$index_sha256" "$events_sha256" "$labels_sha256" "$audit_sha256" "$proof" none
```

The worker checks the current physical UUID, locks, occupancy, pinned
source and software lock, and existing proof before fitting. Save the
common run root with one `$condition-seed$seed` output per fit. Replay
the existing run archives and produce the paired comparison in the locked
training environment.

```bash
python -m cv_final_project.bottle_scale_followups_summary "$stage" --source "$source" > "$stage/summary.json"
```

Use the per-arm `predictor.jsonl`, `duplicate.jsonl`, `forecast.jsonl`
and `oracle.jsonl` or `direct.jsonl` histories to compare learning curves
by capacity, training size and seed. W&B uses the same condition and arm
keys for epoch metrics. Compare train-to-validation gaps and whether
validation loss is still improving by the fixed final epoch. Treat any
late-epoch degradation as a result under the fixed training budget.

### H2 proof and retry handling

Retain each fit and qualification directory with its `receipts` entry
inside the same stage. After all six H2 fits complete, replay H2 before
opening any H3 qualification or fit.

```bash
(set -o noclobber
 python -m cv_final_project.bottle_scale_followups_summary "$stage" --source "$source" --h2 \
     > "$stage/h2-proof.tmp") &&
ln "$stage/h2-proof.tmp" "$stage/h2-proof.json" &&
h2_proof=$(sha256sum "$stage/h2-proof.json" | cut -d' ' -f1)
```

Review H2 controls and record acceptance. Use the hash as the final worker
argument for both H3 qualification and H3 fit (in place of the final
`none` above). H3 checks the proof and independently replays the H2
archives again, requiring matching source, release and expanded training
and validation identities. Full H2+H3 replay also checks the H2 proof.
The H2 proof is emitted only after all expected six runs and their
qualifications pass. Summary checks enforce the planned profiles, epoch
histories, optimizer update totals, archive hashes and successful receipts
for each run. Training label row IDs are saved in `training-rows.npy` and
bound to the summary by SHA-256. Balanced accuracy, macro-F1, failure
precision, failure recall and weighted validation loss are independently
recomputed from each classifier's saved probabilities. Validation folders
with partial attempts or inconsistent source or membership fail replay.

Use the worker's host, GPU UUID, boot ID, PID and process start ticks
to reconcile interrupted attempts. Before moving or retrying a failed
attempt, verify its worker and children exited, the GPU lease was released
and no worker still owns either destination. Keep the result directory
and receipt together under a unique archive path outside the canonical
fit names, and preserve the last valid qualification for that exact
source, proof, release and device. Use the same stage condition and seed
names only after the failed attempt and receipt are archived. Never
break a live lock or overwrite failed evidence. A change to source,
device, settings or release requires fresh qualification and matched
proofs. Record any unmatched expected scene IDs as coverage gaps and
resolve them with the release owner before fitting or comparing results.
