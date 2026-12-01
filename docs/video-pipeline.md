# LIBERO video pipeline and server handoff

This implements part 2: load recorded video and prepare it for a frozen V-JEPA
encoder. It does not reintroduce forecasting architectures, train models, prove
fit, or evaluate VLM forecasting baselines.

```
Published LeRobot v3 demonstrations ------------------------+
                                                           |
BDDL -> LIBERO simulator -> pretrained policy -> recordings -+-> episode manifest
                                                                  |
                                                         causal clip dataloader
                                                                  |
                                                         frozen V-JEPA features
                                                                  |
                                                     partner's prediction heads
```

BDDL files configure simulator tasks; they are not videos or trajectories. A
policy chooses robot actions; V-JEPA encodes observed video. Intermediate event
labels (drop, placement, closure) still require simulator predicates or annotation.
The loader does not invent labels from robot state, task descriptions, or success.

## What is implemented

- `video/data.py`: portable episode manifest, constant-rate timestamp validation,
  PyAV decoding by presentation timestamp, episode-bounded windows, NumPy batches,
  and an optional multiprocessing PyTorch DataLoader.
- `video/lerobot.py`: reads LeRobot **v3.0** Parquet metadata directly, without
  importing the LeRobot policy/simulator stack. Resolves task names from frame
  rows and handles shared video files using per-episode video offsets. The linked
  dataset's metadata does not itself contain per-episode task labels, and
  `tasks.parquet` stores descriptions in a pandas index column; both are handled.
- `video/encoder.py`: checkpoint-specific video processing, frozen encoder-only
  inference, per-clip token mean pooling, and an explicit feature cache. No video-
  wide pooling that would expose future frames to earlier predictions.
- `video/__main__.py`: `fetch`, `import`, `inspect`, and `encode` commands.
- `video/server.py`: Linux preflight, task listing, direct BDDL simulator smoke
  recording, and a pinned LeRobot pretrained-policy rollout launcher.
- `video/policy_eval.py`: binds the resolved LIBERO asset snapshot in each policy
  subprocess, then delegates all policy inference to the upstream evaluator.
- `configs/video/libero-vjepa.json`: initial clip/timing settings.
- `server/pyproject.toml` and `server/uv.lock`: isolated, pinned Linux policy and
  simulator dependencies. The main project's environment remains usable on CPU.

## 1. Load a published demonstration, on Mac or Linux

From the repository root:

```sh
make setup
make test PYTEST_ARGS="-q"
uv run --locked python -m cv_final_project.video fetch \
  --root datasets/libero-example \
  --output outputs/libero-example/episodes.json \
  --episode-ids 0 \
  --max-download-mb 512
uv run --locked python -m cv_final_project.video inspect \
  --manifest outputs/libero-example/episodes.json \
  --config configs/video/libero-vjepa.json \
  --output outputs/libero-example/inspection
```

`fetch` defaults to dataset `lerobot/libero_10` at commit
`551d7d86f25edd0ffeda8b60053c15438cfd1d6a`. The selected external camera is
`observation.images.image`; use `--camera observation.images.wrist_image` for
wrist recordings. Selected episode IDs are not task IDs. The command prints the
actual task description and frame count. Episode 0 is the two-mugs/two-plates
task, not the microwave task.

One video file can store many episodes. Selecting one episode can still require
a large shared video download (the completed local smoke download occupied
364 MiB). The budget counts advertised sizes of all requested files, including
cached ones, and fails before downloading a file that would exceed it. Downloads
are restricted to metadata and the selected episodes' frame tables/camera files.
They do not include model weights. A source marker prevents mixing dataset
revisions in one download directory. A failed download can be retried with the
same root/revision; a complete manifest is written only after import succeeds.

Inspect `inspection/observed-preview.png` with Preview or any image viewer and
`report.json` in an editor. The preview shows eight sampled panels from the last
observed clip with episode-relative timestamps.

For already-downloaded or newly recorded LeRobot v3 data:

```sh
uv run --locked python -m cv_final_project.video import \
  --root /path/to/local/lerobot-dataset \
  --output outputs/local-import/episodes.json \
  --episode-ids 0 1 --split unassigned
```

If the dataset uses another camera key, pass `--camera`. Earlier LeRobot versions,
variable-frame-rate episodes, and noncontiguous frame tables fail explicitly;
convert them deliberately rather than relying on silent approximations. Output
manifests/cache/inspection directories refuse overwrites; use new output paths.

## Data contract and timing: agree on this with the architecture owner

```python
from cv_final_project.video import (
    VideoWindowDataset, WindowConfig, iter_batches, make_torch_dataloader,
)

config = WindowConfig.from_json("configs/video/libero-vjepa.json")
dataset = VideoWindowDataset("outputs/libero-example/episodes.json", config, "train")
batch = next(iter_batches(dataset, batch_size=1))
# Or, with an encoder extra installed:
loader = make_torch_dataloader(dataset, batch_size=1, shuffle=True, seed=2026, num_workers=0)
```

| Key | Batch shape | Meaning |
|---|---|---|
| `observed` | `[B,S,3,F,H,W]`, uint8 | Only completed observed RGB clips |
| `future` | `[B,K,3,F,H,W]`, uint8 | Separate future-supervision clips |
| `observed_times` | `[B,S,F]`, seconds | Episode-relative time per input frame |
| `future_times` | `[B,K,F]`, seconds | Target frame times; NaN for invalid clips |
| `future_mask` | `[B,K]`, bool | Whether each whole future clip exists |
| `cutoff_seconds` | `[B]` | Time of last observed frame |
| `window_start_frame` | `[B]` | First observed frame index within the episode |
| `episode_id`, `task`, `camera` | Lists of strings | Provenance; not automatic task-model inputs |

Here B=batch, S=history clips, F=frames/clip, K=future targets. NumPy batching
returns arrays. The PyTorch helper returns CPU tensors for numeric arrays and
keeps strings as lists; move only what is needed to the accelerator. Decoder
handles are opened within each item fetch rather than shared between workers.
Increase workers deliberately after a server smoke test; zero is the initial
portable setting. Pass a new seed/iterator for a new shuffled epoch as desired.

Defaults at the linked demonstrations' **10 fps**:

- Each clip has 64 real frames with stride 1: first-to-last span **6.3 seconds**.
- Two observed clips start 16 frames apart: first input covers 0–6.3 seconds;
  second covers 1.6–7.9 seconds. The first prediction cutoff is 7.9 seconds.
- Future offsets **0.1, 1.0, and 2.0 seconds are measured from cutoff to the
  FIRST target frame**, not to the end of the target clip. The first targets
  cover 8.0–14.3, 8.9–15.2, and 9.9–16.2 seconds.
- Future clips are wholly after the observed cutoff. Their full durations matter
  when interpreting embedding targets; a 1-second start offset is not a point
  target at 1 second. All frame times are returned explicitly.
- A new window starts every 16 frames. Windows never cross an episode boundary.
- Offsets must map to integer frames at each episode's fps; misaligned offsets
  fail rather than being rounded silently. At a different fps the number of
  frames per physical offset changes. Keep the chosen physical intervals recorded.

Missing future clips are zero-filled with `future_mask=False`; invalid target
times are NaN. Those are padding, not negative examples or real black videos.
**Apply the mask in the future loss.** A tail window can have no future targets;
skip its future loss, while a separately available task label could still be
useful. The feature extractor never encodes invalid padding. This initial
configuration can leave few valid targets in shorter tasks; inspect counts and
coordinate clip settings with the encoder/model owner before scaling data.

Video PTS decoding selects preceding frames (within a strict tolerance), never
borrows the next episode, and errors on missing/inconsistent timestamps. Optional
`resize: [height,width]` makes mixed-resolution batches stackable; it is recorded
in cache provenance. Otherwise batch homogeneous resolutions. Checkpoint-specific
resizing/cropping/normalization still happens in the V-JEPA processor.

Manifests assign each episode one explicit split. Duplicate episode IDs in a
manifest are rejected. The initial `fetch` assignment `train` is a smoke-test
convention, **not a validated train/val/test protocol**. The linked dataset only
advertises a train partition. Do not independently import the same trajectory
into different split manifests. Part 3 should decide and persist episode/task-
level assignments before model selection. Never randomly split overlapping
windows. Event labels and trained prediction heads are not part of this module.

## 2. Install and check your partner's NVIDIA Linux server

The separate server environment pins LeRobot to inspected source commit
`e5be0c16be1df4ae004abb4167842a7456c4cd54`. It includes the LIBERO, policy, and
evaluation extras, plus this repository in editable mode. Use uv and Python 3.12:

```sh
# Run from this repository's root on Linux.
nvidia-smi
uv sync --project server --locked
uv run --project server --locked python -m cv_final_project.video.server preflight \
  --output outputs/server-preflight
uv run --project server --locked python -m cv_final_project.video.server tasks \
  --output outputs/libero-tasks
```

Preflight checks CUDA availability and the installed LeRobot commit, and writes
versions, GPU names, and the CUDA runtime to `environment.json`. The server lock
selects CUDA-capable PyPI torch 2.15.0 and CUDA 13 runtime packages; it needs a
compatible NVIDIA driver. Do not install/change server drivers automatically.
If that stack does not match the server, capture `nvidia-smi` and the error and
resolve/pin a compatible environment before running expensive model downloads.
There is no claim yet that this lock has been installed or executed on Linux.

LIBERO uses native rendering dependencies. The commands default to
`MUJOCO_GL=egl` and `PYOPENGL_PLATFORM=egl` before simulator imports. The host
must provide a working EGL/OpenGL driver. Simulator packages, assets, and
checkpoint access are real integration requirements, not unit-test evidence.
LIBERO's initial config is scoped to the output directory unless the user has
already set `LIBERO_CONFIG_PATH`; no interactive prompt is fed arbitrary answers.
The pinned hf-libero 0.1.5 wheel contains BDDL but not scene assets. For smoke
and rollout commands, `lerobot/libero-assets` is resolved to a commit and fetched
to an immutable Hub snapshot before simulation. Its revision/path is recorded in
`assets.json` and the trajectory provenance. Use `--assets-revision <recorded-sha>`
for repeats. This requires asset download access on the server. A run-local copy
of the LIBERO config points to those assets; external configs are not overwritten.
The pinned helper's asset-cache binding is set in the parent and a small policy
subprocess bootstrap so upstream does not silently use a different unversioned
cache. This source-level integration is covered by small binding tests but still
requires actual Linux simulation validation.

## 3. Prove BDDL environment construction/rendering

```sh
uv run --project server --locked python -m cv_final_project.video.server smoke \
  --task-query microwave --seed 0 --steps 200 \
  --output outputs/libero-neutral
uv run --project server --locked python -m cv_final_project.video inspect \
  --manifest outputs/libero-neutral/episodes.json --split smoke \
  --config configs/video/libero-vjepa.json \
  --output outputs/libero-neutral/inspection
```

The command resolves a unique task by name/language, loads its actual BDDL file,
constructs the offscreen environment, resets it, steps neutral actions, and saves
RGB video plus actions/rewards/done/success diagnostics and **actual normalized
simulator timestamps**. The manifest records task, BDDL hash, seed, and camera
orientation (raw agentview images flipped vertically). This is a seeded simulator
reset, not the benchmark's preset-init-state evaluation protocol. Inspect the
orientation against published/policy images before mixing recordings.

A neutral-action video proves stepping/rendering only. It is not an expert
trajectory, a policy success, or a model-fit result.

## 4. Prove a real clip runs through the pretrained V-JEPA encoder

Use either the published-demo manifest or the simulator smoke manifest:

```sh
uv run --project server --locked python -m cv_final_project.video encode \
  --manifest outputs/libero-neutral/episodes.json --split smoke \
  --config configs/video/libero-vjepa.json \
  --device cuda --clip-batch-size 1 --max-windows 1 \
  --output outputs/libero-neutral/vjepa-features
```

Defaults: `facebook/vjepa2-vitl-fpc64-256`, pinned revision
`b3c1679b7c34d3255ef3547f27c7b226aefab26f`. This downloads the real checkpoint
only when explicitly running `encode`. CUDA is checked before downloading weights.
The processor's temporal resampling is disabled so it preserves loader-selected
frames/times; its checkpoint-specific spatial processing is retained. The
encoder uses eval mode, no gradients, and `get_vision_features` to avoid confusing
the pretrained V-JEPA predictor's output with the encoder features.

Each cached NPZ contains `[S,D]` observed embeddings and separate `[K,D]` future
embeddings, target masks, frame times, episode/task/camera IDs, and starting frame.
Use only the observed embeddings as model inputs; future embeddings are labels.
Cache manifests record the input-manifest hash, exact encoder/dataset revisions,
pooling rule, window config, versions, device, counts, and output shapes. A cache
is complete only when its `manifest.json` exists. Files are streamed one window
at a time, but overlapping observed clips are recomputed in this reference
implementation. Do not change pooling or frame sampling without creating a new
cache. The example embedding width is discovered from the model, not hardcoded.

## 5. Run a frozen pretrained policy and record new trajectories

```sh
uv run --project server --locked python -m cv_final_project.video.server rollout \
  --task-query microwave --episodes 1 --seed 0 \
  --policy-id lerobot/pi0_libero_finetuned \
  --output outputs/pi0-microwave
```

The policy revision defaults to main, is resolved to a commit once, and is logged
before use. For repeat experiments pass `--policy-revision <recorded-sha>`.
The full checkpoint (including processors/stats) is cached; no policy training
or Hub upload is requested. Checkpoint access may require authentication/license
acceptance. Do not put tokens in commands, code, or Git.

The launcher delegates inference and environment pre/post-processing to pinned
`lerobot-eval`, enables local trajectory recording, and imports each recording
into our manifest format with split `unassigned`. It runs **one episode per
process/directory**, sequentially for larger `--episodes` values. This avoids the
inspected upstream recorder's directory reuse across evaluation batches, at the
cost of reloading the policy per episode. Logs stay beside each run. Official
policy evaluation summaries and recorded next.success/next.done/state/actions
stay in the original LeRobot outputs; finer event labels are not inferred.

Task queries are resolved against the simulator's names, not guessed from HF task
indices. Checkpoint-specific observation names can be supplied with
`--rename-map path/to/mapping.json`. Do not blindly rename different camera views
or robot state conventions: inspect the checkpoint config and upstream errors.
The default LIBERO-trained checkpoint is a starting integration target, not a
claim that compatibility or success has been measured here.

Optional `--max-steps 20` makes a bounded policy smoke run; capped episodes are
not task-success evaluation and can be too short for a 64-frame clip. Omit the
cap for actual collection. Each imported manifest under `seed-*/episodes.json`
can be used with `inspect`/`encode --split unassigned`. Trajectory timestamps are
LeRobot step-index/render-fps time, not inference wall-clock latency. No automatic
server access, remote deployment, checkpoint training, or uploads occur.

## Verification and current limits

Locally completed on November 22, 2026, macOS arm64 / Python 3.12.14:

- Real pinned episode 0: 214 frames, 10 fps, two mugs to two plates, nine windows.
  Batch shapes are observed `[1,2,3,64,256,256]`, future `[1,3,3,64,256,256]`;
  the first three target masks are true. The preview was visually inspected.
- Real episode 1: 284 frames, beginning 21.4 seconds into the shared video,
  thirteen windows. All **22 windows** across both episodes decoded and passed
  input-shape and future-timing checks. This is real-data loading evidence.
- Unit tests use tiny locally generated lossless videos and LeRobot-like Parquet
  files. They exercise episode offsets, timestamp seeking, no future-frame
  selection, masks, split IDs, config errors, batching, export/CLI, download
  budgeting/pinning (mocked network), and server command construction.
- Optional CPU checks instantiate the **actual Transformers V-JEPA processor and
  a tiny randomly initialized encoder**, with no weights/network downloads. They
  verify API compatibility, pooling, freezing, and pre-download CUDA rejection.
  They do not validate a pretrained encoder on a real video.
- Both environment lockfiles were resolved. The server's CUDA torch selection
  is inspected/tested; Linux installation/execution is still unverified.

The final optional CPU suite passed **77 tests**. A clean core-only installation
also passed **69 tests with two intentional optional skips**, without torch or
Transformers installed. Run `make test` for core checks and `make test-encoder`
for optional CPU checks.
CI has separate core/encoder CPU configurations and downloads no pretrained
weights or datasets in tests. No Linux CI result is claimed until CI actually runs.

Pending server evidence: successful environment rendering, pretrained V-JEPA
features from a real clip, and a compatible pretrained-policy rollout. No success
rates, event-level labels, model quality, overfitting, or forecasting results are
claimed. Datasets, caches, and simulator/policy outputs stay in ignored directories.

Upstream references:
[dataset](https://huggingface.co/datasets/lerobot/libero_10),
[V-JEPA checkpoint](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256),
[Transformers V-JEPA usage](https://huggingface.co/docs/transformers/model_doc/vjepa2),
[LeRobot LIBERO](https://huggingface.co/docs/lerobot/libero),
[π₀](https://huggingface.co/docs/lerobot/pi0),
[LIBERO environment code](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/libero/envs/env_wrapper.py).
