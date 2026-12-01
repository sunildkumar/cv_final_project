# LIBERO video collection: handoff to Sunil's GPU agent

## Current published dataset — December 1, 2026

The public dataset is [sunildkumar/libero-event-forecasting](https://huggingface.co/datasets/sunildkumar/libero-event-forecasting),
verified by the publishing agent at Hub commit
`f631bbda6c1bb940ee6b9a8572b84187d87a8f64`. It contains all **1,073** recorded
production trajectories: **369 successes and 704 timeouts**, with no interventions.
See the [publication report](experiments/libero-all-attempts-release.md) for
source revisions, artifact locations and readback evidence. This consolidation
does not rerun that experiment or claim new GPU verification.

Task 4's **150 recordings (19 successes, 131 timeouts)** remain published.
Aditya confirmed that downstream experiments may filter task 4 out; the original
release must stay intact. Removing only task 4 leaves **923** trajectories
(350 successes, 573 timeouts). The earlier **900-video** quota-selected subset
is a different inventory across nine tasks (350 successes, 550 timeouts).
Choose and record the exact inventory before defining experimental splits.
No filter or train/validation/test assignment is applied by this documentation.

The commands below describe the collection and publication workflow, whose
original target was 1,000 quota-selected videos. The run exhausted task 4's cap
one success short, and the final publication deliberately includes all attempts.
Pretrained robot-video embeddings, cache-bound labels and forecasting training
remain separate work.

The W&B project [cv-final-project/libero-forecasting](https://wandb.ai/cv-final-project/libero-forecasting)
exists for subsequent real-data training. Collection does not start W&B runs or
reuse the synthetic experiment project.

## Goal and contract

Produce 1,000 usable **simulated** LIBERO-10 trajectory videos, 100 per task,
with at least 20 observed failures and 20 observed successes per task. This is
a configurable collection target, not an achieved result. Use the frozen
pretrained `lerobot/pi0_libero_finetuned` policy, without policy training.

The [production plan](../configs/video/libero-collection.json) pins checkpoint
`45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f` and scene assets
`0b3ea86be5fe169d0fd036ae63d1070ec09e90f6`. The existing server lock pins
LeRobot `e5be0c16be1df4ae004abb4167842a7456c4cd54` and hf-libero 0.1.5.
Those Hub revisions were resolved on November 29, 2026. The policy's camera
keys are `observation.images.image` (external) and `observation.images.image2`
(wrist); its state width is 8 and action width is 7. Both cameras and state feed
the robot policy; only external RGB enters the forecasting video dataset.

Each task first gets 80 unmodified attempts. If failures are scarce, subsequent
attempts alternate Gaussian noise on six motion coordinates and a stationary,
open-gripper intervention. Initially they start at step 150 of the 600-step cap;
if failures remain scarce after 20 fallback attempts, later interventions start
at reset. They operate in physical, postprocessed relative-action space and are recorded
explicitly and clipped to [-1,1]. **An intervention does not imply failure**:
only the simulator's task-success predicate determines the outcome. After the
failure quota is met, remaining attempts use the unmodified policy. Collection
stops when enough actual outcomes exist, or fails after 150 attempts per task.
Natural rollout failures alone need no intervention.

The release selects the first 20 failures, first 20 successes, then earliest
remaining candidates to reach 100 per task. Every valid candidate stays on disk
and in the uploaded attempt ledger. This outcome selection changes prevalence:
do not report its aggregate as an unbiased policy success rate. Exceptions,
invalid actions, corrupt videos and simulator crashes stop the task and are
collection errors, never negative examples. If the policy cannot produce enough
successes, stop and diagnose compatibility instead of collecting 1,000 trivial
failures. If interventions cannot meet the failure quota, retain the incomplete
report and revise the protocol explicitly; never relabel or silently relax it.

## Architecture

`video.collection_runtime.LiberoRuntime` owns simulator and pretrained policy
inference. Its preprocessing/action pipeline follows the pinned upstream
[evaluation implementation](https://github.com/huggingface/lerobot/blob/e5be0c16be1df4ae004abb4167842a7456c4cd54/src/lerobot/scripts/lerobot_eval.py).
It resets policy queues/processors each episode, keeps benchmark init states,
records the actual executed action separately from the proposed action, and
stops at the first success, terminal transition, environment time limit, or
collection step cap. No automatic environment reset can replace the final frame.

`video.collection` handles bounded scheduling, resumption, outcome selection,
video verification, manifests, censored labels and upload. Its core works on CPU.
The optional `hub` extra adds Hugging Face **Datasets**. `load_release()` returns
a native `datasets.Dataset` with `datasets.Video(decode=False)`; the existing
`LiberoEmbeddingDataset` is a separate **PyTorch** training dataset. They serve
different purposes. Hub packaging uses the documented
[VideoFolder metadata format](https://huggingface.co/docs/datasets/video_dataset).

## 1. Prepare an isolated server checkout and credentials

Read this document, the PR Agent Log, `AGENTS.md`, `docs/video-pipeline.md`, and
`docs/libero-embedding-data.md`. Fetch the PR and check out its exact reviewed
head in a separate checkout. Record `git rev-parse HEAD`; do not modify active
synthetic jobs or their environments. Use uv 0.11.17 / Python 3.12.

The collector refuses tracked implementation changes and records the code
commit and server lock digest. Only the unrelated Finder `.DS_Store` is exempt.
Verify current host, GPU identities, occupancy and exclusive ownership before
launching. The parallel launcher acquires the project's GPU leases and uses
one device for CUDA and EGL in each worker. Each worker receives disjoint
task IDs from the same plan.

The public pi0 checkpoint references a tokenizer in the gated
[PaliGemma repository](https://huggingface.co/google/paligemma-3b-pt-224).
Before reserving a GPU, request access with the Hugging Face account used on
the server, then verify that its read login can load the tokenizer. An existing
server login can work once the account has access. Uploading the final dataset
requires separate write access to the destination.

Provision credentials through the existing secure credential path. Aditya's
local `.env` is ignored by Git. In a trusted shell, load an already-provisioned
root `.env` without enabling tracing:

```sh
set -a
source .env
set +a
export WANDB_ENTITY=cv-final-project
export WANDB_PROJECT=libero-forecasting
export WANDB_BASE_URL=https://api.wandb.ai
# Set CUDA_VISIBLE_DEVICES to the one physical GPU UUID assigned by Sunil.
nvidia-smi
uv sync --project server --locked
uv run --project server --locked --no-sync python -c \
  'from transformers import AutoTokenizer; AutoTokenizer.from_pretrained("google/paligemma-3b-pt-224", token=True)'
uv run --project server --locked --no-sync python -m cv_final_project.video.server preflight \
  --output outputs/libero-collection-preflight
```

The server lock uses PyTorch 2.11.0 and torchvision 0.26.0 from the CUDA
12.8 index, compatible with the NVIDIA 575 series driver on floodcity.
Use Linux with an NVIDIA driver that supports CUDA 12.8. Keep this runtime in
a separate checkout or set `UV_PROJECT_ENVIRONMENT` to its own virtual
environment so an existing server environment can remain in use. CUDA
preflight checks CUDA discovery and the pinned LeRobot revision. The six-video
pilot is the first end-to-end test of LIBERO rendering and the pretrained
policy together. Record host/GPU UUID, disk space, versions and asset/checkpoint
download costs. The collector records GPU model and versions; record allocation
and occupancy evidence separately.

## 2. Qualify a bounded pilot before scaling

The [pilot plan](../configs/video/libero-collection-pilot.json) targets six videos
on task 0 with at least one success and one failure; it allows at most 12
attempts. It uses different seeds/output from production. Do not upload this
qualification corpus as the final 1,000-video dataset.

```sh
scripts/libero-collect.sh configs/video/libero-collection-pilot.json \
  outputs/libero-collection-pilot
uv run --locked python -m cv_final_project.video.collection prepare \
  --plan configs/video/libero-collection-pilot.json \
  --collection outputs/libero-collection-pilot \
  --output outputs/libero-pilot-release
uv run --locked --extra hub python -m cv_final_project.video.collection validate-hf \
  --plan configs/video/libero-collection-pilot.json --output outputs/libero-pilot-release
uv run --locked python -m cv_final_project.video inspect \
  --manifest outputs/libero-pilot-release/episodes.json \
  --config configs/video/libero-vjepa.json --split unassigned \
  --output outputs/libero-pilot-inspection
```

Review natural/induced videos, final frames, action traces, success timing, camera
orientation and robot behavior. Confirm meaningful policy control, a genuine
success and actual unsuccessful trajectories. Measure wall time and disk per
trajectory before estimating production cost. `rollout_wall_seconds` excludes
policy loading and video writing; record total command wall time separately.
Do not attribute a changed outcome causally to intervention without paired
controls. No pixel-error or forecasting-quality claim follows from this pilot.

At 20 Hz the existing 64-frame clips span 3.15 s, the two-clip history spans
3.95 s, and future offsets name the **start of a whole target clip**. Inspect
per-episode usable window counts and future masks. Short episodes can contribute
no complete histories. Do not lengthen completed successes with frozen frames
to manufacture pre-event context. If useful pre-event coverage is inadequate,
record it and revise timing/context settings before production or embedding.

## 3. Collect and audit the full release

After the real pilot passes, use the reviewed runtime and production plan.
On floodcity, start this from the repository root inside a tmux session.
Use a fresh output path for a new collection or the same output path to resume.

```bash
tmux new-session -s libero-1000
```

Inside the session:

```bash
set -o pipefail
out="$HOME/cv_final_project/outputs/libero-collection-1000"
mkdir -p "$out"
timeout --signal=TERM --kill-after=60s 12h \
  uv run --project server --locked --no-sync \
    python -m cv_final_project.video.collection_parallel \
    --plan configs/video/libero-collection.json --output "$out" --devices 0 2 \
  2>&1 | tee -a "$out/dispatcher.log"
```

Detach with `Ctrl-b d` and reattach with `tmux attach -t libero-1000`.
GPU 0 collects tasks 0, 2, 4, 6 and 8. GPU 2 collects tasks 1, 3, 5, 7 and 9.
Both write to the same collection root. Per-launch metadata and task logs
are under `.orchestration/`. Each GPU is released when its queue finishes.
On the first worker failure, the dispatcher stops starting tasks and lets
the other in-flight task finish before returning a failure status. On retry
it skips complete tasks and delegates partial task verification to the
existing receipt-based resume path. Keep the original plan, checkout commit,
and runtime for resume.

Once all tasks finish, prepare and validate a separate local release.

```bash
uv run --locked python -m cv_final_project.video.collection prepare \
  --plan configs/video/libero-collection.json --collection "$out" \
  --output outputs/libero-release-1000
uv run --locked --extra hub python -m cv_final_project.video.collection validate-hf \
  --plan configs/video/libero-collection.json --output outputs/libero-release-1000
```

Maximum production budget: 1,500 candidate episodes and 900,000 environment
steps. The release requires exactly 1,000 videos and at least 200 failures and
200 successes, distributed per task. No throughput or success rate is assumed.
The single-GPU script stops on the first nonzero exit. A task report is written only when
the task completes or exhausts its budget. Per-task logs and atomic per-episode
receipts preserve progress during interruption. Use an appropriate external
wall-time limit and process supervision for the host; step budgets do not
interrupt hung driver/policy calls.

Rerunning the script resumes completed receipts under the same plan and Git
commit. It verifies video/NPZ checksums and replays resets for skipped attempts
to advance the pinned benchmark init-state counter. It never claims simulator
bitwise determinism. Partial attempts are moved to `abandoned-*`, not counted.
Each task has an atomic directory lock. After a killed process leaves a lock,
check that no owner survives before manually removing **only** that lock
directory. Do not run the same task twice. A new plan or runtime needs a fresh
collection root. Fresh release directories refuse overwrites.

The release contains MP4s, VideoFolder JSONL metadata, executed/proposed actions,
per-transition success/reward/done arrays, portable `episodes.json`, immutable
plan/runtime provenance, all-candidate outcome ledger and a SHA-256 inventory.
It excludes runtime configs, local logs, credentials, abandoned files and
unselected candidate media. Original candidate artifacts remain on the server.

### Prepare the complete recorded inventory

The [all-attempts release scope](../configs/video/libero-release-all-attempts.json)
packages every valid production rollout across all ten tasks, including task 4,
which reached the cap one success short of the original selection quota.
It preserves the original plan, seeds, simulator outcomes, and stopping
reasons, and keeps the six-video pilot separate.

```bash
plan=configs/video/libero-collection.json
scope=configs/video/libero-release-all-attempts.json
uv run --locked --extra hub python -m cv_final_project.video.collection prepare \
  --plan "$plan" --release-scope "$scope" --collection "$COLLECTION" --output "$RELEASE"
uv run --locked --extra hub python -m cv_final_project.video.collection validate-hf \
  --plan "$plan" --release-scope "$scope" --output "$RELEASE"
```

The sealed release includes a portable `episodes.json` manifest for
encoding. Its scope digest gives this inventory a separate release identity.
Use the same scope file for validation and publishing. Experimental splits
remain unassigned.

## 4. Clip, label and encode using the existing pipeline

Clips are logical, causal windows over full videos; there is no need to store
overlapping duplicate MP4s. Freeze the window configuration first. Use the
published manifest unchanged so its byte identity continues to bind caches.
After CUDA encoder qualification on an allocated device:

```sh
uv run --project server --locked python -m cv_final_project.video encode \
  --manifest outputs/libero-release-1000/episodes.json \
  --config configs/video/libero-vjepa.json --split unassigned \
  --device cuda --clip-batch-size 1 --max-windows 1000000 \
  --output outputs/libero-features-1000
uv run --locked python -m cv_final_project.video.collection labels \
  --source-manifest outputs/libero-release-1000/episodes.json \
  --cache-manifest outputs/libero-features-1000/manifest.json \
  --horizon-seconds 3 --output outputs/libero-targets-h3.json
```

The explicit large window cap requests the full corpus (producer clamps to the
available count); check `cached_windows == available_windows`. The encoder's
default cap is **one window**, so do not omit this option. This is frozen
V-JEPA encoding, not policy inference or model fitting. Root-only CPU machines
can prepare, validate and upload the release without pretrained weights.

The initial concrete label is **task success strictly after the cutoff and
within 3 seconds**, with a closed right endpoint. The source success after action
i belongs to video frame i+1. The target sidecar contains `[event_label,
supervision_mask]`: mask zero for already-successful cutoffs or insufficient
follow-up without an observed event. A failure-video tail is not automatically
a valid negative. Mask this primary loss separately from `future_mask`, which
describes availability of whole future-embedding clips. This label is a useful
explicit starting point; it is not a timestamped robot failure detector.

`LiberoEmbeddingDataset(..., split="unassigned", target_manifest=...)` can read
these features and targets. All split assignments remain `unassigned` until
Aditya defines the protocol. Use cache-bound task split sidecars for held-out
tasks. Repeated task/init-state combinations must remain together for any
episode-level protocol. The synthetic XY trainer does not accept this event
target/loss contract; robotics training and VLM baselines remain subsequent work.
Keep cache/target artifacts in ignored output directories, retain their hashes,
and document their server locations. Raw-video publication below does not
silently include pretrained caches or claim their qualification.

## 5. Publish the audited videos and verify the Hub revision

Use the publisher only for a sealed release and the intended Hub destination.
Run with a Hugging Face login that has write access to that dataset. Keep the
receipt outside the sealed release.

```bash
uv run --locked --extra hub python -m cv_final_project.video.publish_libero \
  --plan configs/video/libero-collection.json \
  --release "$RELEASE" --receipt "$PUBLISH_RECEIPT"
```

For the all-attempts release, add
`--release-scope configs/video/libero-release-all-attempts.json`. The publisher
validates the release locally, uploads it, and records the immutable Hub
commit. It then checks all episode IDs and outcomes at that commit, verifies
the published inventory checksum, and reads back one success and one
unsuccessful video and trajectory per task. If readback fails after upload,
rerun with the same receipt path to verify the recorded commit.

The Hub storage partition named `train` is the unsplit inventory, not the future
experimental training split. Verify representative downloaded videos/NPZs
against the uploaded inventory and visually inspect natural/induced outcomes.
If automatic Hub builder detection differs, use the explicit `videofolder`
loader and `hf://datasets/<repo>/releases/<plan-hash>/videos` path from the card.

Finish with a standalone `docs/experiments/` report: exact PR commit, source and
lock hashes, commands, task/init-state membership, all candidate/released counts,
natural versus induced outcomes per task, errors, durations and storage, visual
and predicate verification, usable clip/label counts, raw artifact locations,
Hub commit and any W&B runs. Update that execution PR's Agent Log and report
observed results in the PR. Historical measured evidence is linked above;
future reruns require their own evidence.
