# LIBERO grouped forecasting protocol and GPU handoff

The approved main experiment forecasts new trajectories of familiar tasks.
Task-held-out generalization is a separate possible follow-up, not a claim of
this split. [configs/libero-grouped-v1.json](../configs/libero-grouped-v1.json)
freezes actual membership, label budgets, timing, encoder, model sizes and fit
rules before training. Do not overwrite it after inspecting model results.

**Completed locally:** the real metadata split audit, CPU optimizer/reload and
twelve-fit workflow checks with fake features, and a W&B SDK offline check.
**Pending on Sunil's server:** pretrained feature generation, the real training
video gate, all twelve full fits and held-out scores. Unit-fixture fitting is
not evidence of robot-event prediction quality.

## Data and frozen membership

Use [sunildkumar/libero-event-forecasting](https://huggingface.co/datasets/sunildkumar/libero-event-forecasting)
at revision `f631bbda6c1bb940ee6b9a8572b84187d87a8f64`, release directory
`releases/addbcfd8e7f7ab47a1c435f52e317a80dcc43aa459875454f2c619390fac9efd`.
The original 1,073 episodes stay published. Task 4's 150 episodes are excluded
from this experiment, leaving 923. Use the all-attempts inventory, not the earlier
900-video quota-selected subset.

The grouping unit is **task ID + benchmark initial-state index**. All episodes
and all windows from one group stay together. There are 50 groups per task.
The target group proportions are 70/15/15; indivisible groups require rounding.
Validation/test rounding priority alternates across tasks. Within each task,
512 seeded candidate group permutations are scored for balance in episode,
success, positive-window and negative-window counts. This uses labels only for
predeclared stratification, never model/test performance. Each task must have
positive and negative supervised windows in every split. Seed is 2026.

| Split | Initial-state groups | Videos | Successful videos | Positive windows | Negative windows | Censored windows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 315 | 647 | 246 | 924 | 11,624 | 1,625 |
| Validation | 68 | 137 | 52 | 199 | 2,477 | 342 |
| Test | 67 | 139 | 52 | 201 | 2,507 | 350 |
| Excluded task 4 | 50 | 150 | 19 | 71 | 3,264 | 526 |

Counts are an actual audit of published metadata under the frozen window
configuration, not a pretrained-cache qualification. The eligible 923 video
SHA-256 values are unique, with no exact byte-hash overlap across splits.
Decoded near-duplicate similarity has not been audited. Repeated initial-state
grouping is enforced even when differently encoded videos have distinct hashes.
The freeze stores fingerprints of the published source manifest, metadata and
inventory. Raw manifests, videos and generated outputs remain ignored by Git;
the checked-in protocol contains reproducibility metadata and assignments.

## Event and auxiliary targets

The primary event is **task success in (cutoff, cutoff + 3 seconds]**. This is
not an invented timestamp for mechanical failure. Windows whose cutoff is
already successful are excluded from primary supervision. A short tail without
an observed event is censored, rather than made negative. If success is observed
inside the horizon, the positive label is valid even when the episode ends
before that horizon finishes.

Use the unchanged `configs/video/libero-vjepa.json`: two observed 64-frame clips
at 20 Hz, starting 16 frames apart; advance windows by 16 frames. The completed
history spans 3.95 seconds. Auxiliary offsets 0.1/1/2 seconds refer to the FIRST
frame of whole 64-frame future clips, not point events. The event-supervision
mask and whole-future-clip validity mask are independent.

Stage a gate-only or full derived manifest from the exact release. The derived
manifest assigns each eligible episode its frozen split and preserves video
geometry. `stage` checks published video byte hashes. `bind` requires complete
window coverage, original staged-source identity, frozen encoder revision,
pooling and timing. It rejects partial caches and mixed profiles. Grouped
bundles freeze a SHA-256 for each NPZ at bind time. The loader checks the bytes it decodes, then checks
shapes, masks and timestamps. Resuming completed fits rechecks train and
validation payloads. The held-out command verifies selections first, then
checks test payloads before writing scores. Use a fresh binding directory for
caches from an older grouped bundle, then repeat qualification before fitting.

## Nested label budgets

Budgets retain whole training groups; they do not split labels by individual
overlapping clips. Per-task seeded rankings put a positive-bearing group and a
negative-bearing group first, then use the remaining deterministic order. Take
ceil(10%/25%/100%) of each task's training groups, with a two-group minimum.
The sets are nested and identical for all four architectures. This is an
explicitly stratified missing-label benchmark, not a simulation of random
annotation availability. Rounding means nominal budgets are approximate.

| Nominal budget | Labeled groups | Videos with labels available | Positive labels | Negative labels | Actual supervised windows |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10% | 36 | 72 | 111 | 1,257 | 1,368 |
| 25% | 81 | 163 | 250 | 2,846 | 3,096 |
| 100% | 315 | 647 | 924 | 11,624 | 12,548 |

Validation/test labels are unchanged at all budgets. The auxiliary GRU uses
valid future targets from **all training groups**, including groups whose event
labels are hidden. No validation/test video enters either training loss.
Other architectures receive primary supervision only. Batches with no relevant
loss skip their optimizer step; on auxiliary-only batches the event head has
no gradient, preventing stale Adam momentum from updating it. All runs use the
same epoch-wise training-window shuffle; optimizer step counts are reported.
Validated tensors are cached lazily on CPU within each fit, avoiding repeated
NPZ decompression on every epoch. Keep the bound cache immutable during runs.

## Follow Sunil's single-example-to-scaled-fit flow

Start with frozen training episode `libero_10/task-00/attempt-0006` (372 frames,
19 windows). Selection uses only training membership and the presence of both
positive and negative windows. Fit all its usable windows rather than turning
the whole video into a single constant label. This is a stricter plumbing gate
than memorizing one scalar and does not rank generalization quality.

Use the final balanced synthetic sizes, with event output width one:

| Architecture | Backbone width | Depth | Event-model parameters |
| --- | ---: | ---: | ---: |
| Current-clip MLP | 208 | 3 | 302,401 |
| Causal GRU | 344 | 3 | 2,838,345 |
| Future-prediction GRU | 344 | 3 | 3,278,793 |
| Causal transformer | 168 | 5 | 1,321,657 |

The transformer has four attention heads and FF width 336. The joint GRU's
future head has width 128 and one hidden layer; both GRUs initialize identical
backbone/event parameters from seed 2026. Dropout is zero, as in Sunil's fitting
gate. Read embedding width from the cache; production requires [2,1024] inputs.
Parameter counts above were checked on CPU for 1,024-wide embeddings and three
future offsets; the extra offsets change the joint head's count relative to
the synthetic one-offset experiment.

The gate uses Adam 0.003 for at most 1,000 full-video optimizer steps, seed 2026.
All four models must decrease BCE, reach BCE <=0.05, have maximum supervised
probability error <=0.1 and reproduce predictions exactly after checkpoint reload.
The auxiliary model must also decrease future MSE and show finite nonzero
auxiliary gradients in its future head and shared GRU. The larger step cap
accounts for fitting 19 mixed-label windows instead of S4's one XY example.
Nonfinite losses/gradients fail the gate. Failed evidence is retained.

Only after that gate passes, run four architectures × three budgets = **12
fits**, each seed 2026, Adam 0.001, batch 128, at most 240 epochs. Auxiliary
weight is 0.1, matching the synthetic pilot. The implementation uses native
PyTorch loops in the existing locked `training/` environment; it does not alter
Sunil's XY-specific Lightning runner or its metrics.

Select checkpoints by the highest **macro task average precision (AP)** on
validation; lower macro task BCE breaks exact AP ties. Stop after 20 epochs
without a better selection or the epoch ceiling. AP averages precision over
recall increments at distinct score thresholds, grouping ties; see the
[standard AP definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).
Each task receives equal weight. Report BCE and Brier score alongside AP, and
train-only per-task event-prior baselines for each label budget. Accuracy is not
the selection metric. Those priors use task identity as a reference; the learned
models receive only observed embeddings. There is no meaningful pixel-error metric for these event
labels, so W&B records event and auxiliary metrics instead of synthetic XY error.

All twelve validation-selected checkpoint and report hashes are bound in
`selection.json` before opening test feature payloads. Test checks every bound
artifact and checkpoint identity before opening test. It writes per-model
predictions, per-task scores, aggregate tables and paired M3-minus-M2 AP
differences at each budget. Test is evaluation only: do not tune configurations
or choose label masks from these scores. Results use **one training seed**;
no training-seed variation or statistical significance is established. Windows
are correlated within groups; any subsequent uncertainty analysis must resample
groups rather than windows. The current comparison reports point estimates.

## Server execution

Use the exact reviewed PR commit in a clean, isolated checkout. Load credentials
securely from a provisioned ignored `.env`; local credentials are not in Git.
All real runs target W&B **entity `cv-final-project`, project `libero-forecasting`**
on `https://api.wandb.ai`. The project was confirmed through its API in this
implementation pass. The supplied W&B key is for the standard endpoint, not
the synthetic Forge endpoint. Names include stage, model, label budget, seed
and a unique suffix. Each run stores the full frozen configuration, Git commit,
dependency/encoder/source fingerprints, and losses/validation curves.

```sh
set -a
source .env
set +a
export WANDB_ENTITY=cv-final-project
export WANDB_PROJECT=libero-forecasting
export WANDB_BASE_URL=https://api.wandb.ai
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# Expose exactly one currently leased physical GPU UUID as CUDA_VISIBLE_DEVICES.
# Verify host occupancy, GPU UUID, driver and available disk through Sunil's workflow.
uv sync --project encoder-cu128 --locked
uv sync --project training --locked --extra cu128

release="$HOME/cv_final_project/outputs/libero-publication.d6XzIT/release"
run_root=outputs/libero-grouped-v1-attempt1
scripts/libero-grouped.sh gate "$release" "$run_root"
# Inspect the real gate report/W&B curves before scaling; the fit runner also checks the gate.
scripts/libero-grouped.sh fit "$release" "$run_root"
# Review all twelve fixed validation selections; do not alter the frozen protocol.
scripts/libero-grouped.sh test "$release" "$run_root"
```

The launcher requires exactly one physical GPU UUID and checks that the
encoder runtime sees one available CUDA device before staging or encoding.

The release path above is the archived floodcity location; verify it exists and
matches this revision. A fresh Hub download must preserve the release layout
and use the pinned revision. Do not use the earlier nine-task package or the
six-video collection pilot as the training source. No extra LIBERO simulator or
robot-policy execution is needed for this stage.

`fit` verifies the passing gate before generating the full caches. Each split is
encoded separately with a frozen encoder, including test for feature preparation
only; no fitting occurs in encoding. Complete cache manifests are reusable after
identity checks. The old LIBERO encoder does not recover incomplete archives:
preserve a failed cache, diagnose the cause, and use a fresh output directory.
Never manufacture a completion manifest for partial features. Encoding cache
outputs are ignored and must remain unchanged once bound.

Fit resumption reuses completed reports only under identical bundle, gate,
code/runtime and checkpoint hashes. Failed attempts are moved aside, preserving
their logs and W&B identity, and retries get new run names. Incomplete optimizer
state is not resumed: that individual fit restarts. Test output refuses an
existing directory. An atomic `.fit.lock` with PID/host prevents simultaneous
fit/resume writers; after a killed job, verify the owner has exited before
removing that stale lock. Apply host-side wall-time supervision; finite step/epoch
budgets do not interrupt a hung driver call. No GPU reservation or server job
has been started from Aditya's machine.

The final comparison is `$run_root/test/comparison.md` with machine-readable
`comparison.json` and per-model `predictions.json`/W&B links. After real execution,
check in a standalone experiment report with exact run/source revisions, all
fit/selection/test artifacts, counts and units, W&B curves, baselines, failed
runs, stopping outcomes and single-seed limits. Update this PR's Agent Log and
headline PR evidence from those actual results.

## Reproduce the metadata freeze and local checks

Obtain only `episodes.json`, `videos/metadata.jsonl`, and `release-inventory.json`
from the pinned release for metadata-only reproduction:

```sh
uv run --locked python -m cv_final_project.libero_protocol freeze \
  --release /path/to/pinned/release --output outputs/reproduced-libero-grouped.json
# Compare its bytes with configs/libero-grouped-v1.json before fitting.
make test PYTEST_ARGS=-q
make test-encoder PYTEST_ARGS=-q
```

CPU fixtures use tiny videos and a fake width-8 encoder. They verify group
isolation, target censoring, hidden-label gradient exclusion, auxiliary masks,
all four actual optimizer/reload gates, twelve fixed fits, resume, and rejection
of altered selections before test access. The real split audit appears in
[the standalone split report](experiments/libero-grouped-split.md).

## Parallel execution across hosts

Use the same clean revision on every worker and a shared canonical stage
directory. Rerun the single-video gate with the parallel revision. Every worker
and aggregate checks the gate and the same staged manifest SHA-256. The stage
can be on NFS. Shard directories can also be copied to the coordinator from
worker-local storage, because their receipts use relative payload paths.

Set `release` and `run` to the pinned release and the shared run root.
The following prepares one deterministic plan. Each shard stays inside a split
and contains whole rollouts. Use more shards than workers when their speeds
differ. Give train and validation shards priority when queueing.

```sh
scripts/libero-grouped.sh gate "$release" "$run"
uv run --locked python -m cv_final_project.libero_protocol stage \
  --release "$release" --protocol configs/libero-grouped-v1.json \
  --output "$run/full-stage"
uv run --locked python -m cv_final_project.libero_parallel plan \
  --stage "$run/full-stage" --output "$run/shard-plan.json" --shards-per-split 12
```

Launch this command once per assigned shard, with exactly one allocated physical
GPU UUID in `CUDA_VISIBLE_DEVICES`. Use the shard names in `shard-plan.json`.
For worker-local storage, use a local `--shard-root` and copy each completed
shard directory into `$run/shards/` before aggregation.
The worker checks each source video hash before encoding, commits complete
rollout directories atomically, and skips checksum-verified complete rollouts
on retry. A rollout interrupted before publication restarts. Files left in a
hidden temporary directory can be preserved for diagnosis.

```sh
uv run --project encoder-cu128 --locked python -m cv_final_project.libero_parallel encode \
  --stage "$run/full-stage" --plan "$run/shard-plan.json" \
  --gate-report "$run/single-video/report.json" --shard-root "$run/shards" \
  --shard train-000 --clip-batch-size 1
```

Aggregate each split once its shards are complete. The assembler checks all
expected windows, source and encoder identities, future-window counts, and
payload hashes. The consolidated manifest is compatible with the existing
dataset adapter, which verifies decoded timing and shapes. The fit bundle uses
only train and validation. Test encoding and assembly may continue while fits
are running. These aggregation and binding commands are CPU-only.

```sh
for split in train validation; do
  uv run --locked python -m cv_final_project.libero_parallel aggregate \
    --stage "$run/full-stage" --plan "$run/shard-plan.json" --split "$split" \
    --gate-report "$run/single-video/report.json" --shard-root "$run/shards" \
    --output "$run/cache-$split"
done
uv run --locked python -m cv_final_project.libero_protocol bind \
  --stage "$run/full-stage" --fit-only --portable --output "$run/fit-bound" \
  --cache-manifests "$run/cache-train/manifest.json" "$run/cache-validation/manifest.json"
```

Assign one worker per model and budget pair. All jobs use the same gate and
train/validation bundle. Locks and output paths are per pair, so different
pairs can write to the same shared root. Use the canonical relative layout if
transferring a fit directory. The report and checkpoint carry their own
worker identity. Set the W&B environment and `CUBLAS_WORKSPACE_CONFIG` as above.

```sh
uv run --project training --locked --extra cu128 python -m cv_final_project.libero_train fit-one \
  --bundle "$run/fit-bound/bundle.json" --gate-report "$run/single-video/report.json" \
  --output "$run/fits" --model causal_gru --budget 10 --device cuda:0 --resume
```

Seal the selections after the twelve fits complete. Aggregate the test split
and bind the full bundle separately. The test command checks that every
training and validation payload identity and target agrees with the already
sealed fit bundle, then opens the test features and evaluates all selections.

```sh
uv run --project training --locked --extra cu128 python -m cv_final_project.libero_train seal \
  --bundle "$run/fit-bound/bundle.json" --fits "$run/fits" --output "$run/fits/selection.json"
uv run --locked python -m cv_final_project.libero_parallel aggregate \
  --stage "$run/full-stage" --plan "$run/shard-plan.json" --split test \
  --gate-report "$run/single-video/report.json" --shard-root "$run/shards" \
  --output "$run/cache-test"
uv run --locked python -m cv_final_project.libero_protocol bind \
  --stage "$run/full-stage" --portable --output "$run/full-bound" \
  --cache-manifests "$run/cache-train/manifest.json" "$run/cache-validation/manifest.json" \
  "$run/cache-test/manifest.json"
uv run --project training --locked --extra cu128 python -m cv_final_project.libero_train test \
  --bundle "$run/full-bound/bundle.json" --fit-bundle "$run/fit-bound/bundle.json" \
  --selection "$run/fits/selection.json" --output "$run/test" --device cuda:0
```

## Validation-only width and depth comparison

Use the `#39` baseline validation curves to decide whether to run a capacity
comparison. The current 12 fits keep their original revision, gate, and output
paths. The options below were counted using the production 1,024-dimensional
inputs and three future offsets. They are candidate shapes. Both width and
depth increase together.

| Head | Current width × depth (trainable parameters) | Approx. 2× backbone (trainable parameters) | Approx. 4× backbone (trainable parameters) |
| --- | ---: | ---: | ---: |
| Current-clip MLP | 208 × 3 (302,401) | 312 × 4 (615,129) | 432 × 5 (1,193,505) |
| Causal GRU | 344 × 3 (2,838,345) | 448 × 4 (5,602,241) | 592 × 5 (11,299,505) |
| GRU with future prediction | 344 × 3 (3,278,793) | 448 × 4 (6,056,001) | 592 × 5 (11,771,697) |
| Causal transformer | 168 × 5 (1,321,657) | 224 × 6 (2,667,841) | 296 × 7 (5,252,521) |

The two GRUs share exactly the same backbone and event head size within each
configuration. The future prediction head adds 440,448 parameters at current
size, 453,760 at the 2× candidate, and 472,192 at the 4× candidate. The
transformer keeps four attention heads and its existing 2× feedforward width
relative to hidden width. Keep the label budget, data order, optimizer, losses,
embedding caches, and seed fixed across compared sizes.

Freeze the first comparison after reviewing baseline validation results. Put
the exact protocol SHA-256 and the evidence motivating the comparison into a
separate capacity plan. Set `model_sizes` to `"current"` for a monitored
current-width control, or to a mapping from the four model IDs to
`[width, depth]` for a candidate. This example illustrates a control plan:

```json
{
  "schema_version": 1,
  "variant": "monitored-current",
  "protocol_sha256": "<SHA-256 of the exact grouped protocol in the fit bundle>",
  "basis": "Matched current-size control for the validation comparison",
  "model_sizes": "current",
  "monitor_every": 1
}
```

Use the same monitoring cadence for all compared widths. Larger cadences
reduce extra work. Every monitored epoch adds a forward-only pass over the
labeled, supervised training windows in that budget. The last epoch is always
monitored. If the selected epoch falls between checks, its training metrics
are measured once after reloading the selected checkpoint. The original
validation check and checkpoint rule still run every epoch. Training monitors
never enter the checkpoint selection or patience calculation.

Use the existing verified gate and fit cache bundles. Qualify each candidate
architecture at the exact revision that will execute its fits. Pass the same
capacity plan bytes and model ID to the gate and fit. Each model has its own
gate directory. A failed gate leaves its report and any logs in that
directory, and other models can proceed as soon as their own gates pass.
An all-four capacity gate also qualifies all four models if every result
passes. Capacity jobs use only a train/validation bundle and their own
output namespace.

```sh
model=causal_gru
uv run --project training --locked --extra cu128 python -m cv_final_project.libero_train single-video \
  --bundle "$run/gate-bound/bundle.json" --capacity-plan "$plan" --model "$model" \
  --output "$capacity_run/gates/$model" --device cuda:0
uv run --project training --locked --extra cu128 python -m cv_final_project.libero_train fit-one \
  --bundle "$run/fit-bound/bundle.json" --gate-report "$capacity_run/gates/$model/report.json" \
  --capacity-plan "$plan" --output "$capacity_run/fits" \
  --model "$model" --budget 10 --device cuda:0 --resume
```

Each fit writes `metrics.jsonl`, validation-selected `best.pt`, and
`report.json` under `fits/capacity/<variant>-<plan hash prefix>/labels-<budget>/<model>/`.
The report binds the curve hash and contains the comparison metrics and
per-task class support at the selected and last epochs. The distinct
`train_eval/macro_task_ap` and `train_eval/macro_task_bce` series use the
same evaluation-time forward pass and equal-task aggregation as validation.
The existing `train/bce` is the optimizer's minibatch statistic. Each
training monitoring pass is restricted to the labeled groups in its budget.
Use the positive and supervised-window counts to account for different class
prevalence between the two splits.

Compare matched model and budget pairs. A widening train/validation gap
alongside worsening validation AP or BCE suggests overfitting. If training
and validation improvements both stall, inspect label support and optimization
before attributing the plateau to capacity. Prefer an increase that improves
validation AP at a matched budget, with BCE and the curve as context. Move
from the 2× candidate to the 4× candidate only if the earlier validation
comparison motivates it. A run uses a single seed, so small differences
remain uncertain. This path reports validation evidence and does not feed
the existing held-out evaluation command.
