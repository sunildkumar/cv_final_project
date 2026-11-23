# 2026-11-22 — LIBERO video; Dataloader

PR: https://github.com/sunildkumar/cv_final_project/pull/6

Branch: `codex/libero-video-dataloader`; base: `dataset-generation` (stacked on
open synthetic-dataset PR #5). Aditya explicitly requested publishing this branch
and opening a PR. Retarget to main after the prerequisite PR merges.

## Work and tooling

Aditya requested part 2 of the team plan after reverting part 1 so Sunil can own
architectures. The expanded context includes reading LIBERO recordings, proving
BDDL environment construction and V-JEPA feature extraction, and investigating
pretrained policy rollout collection through LeRobot. Aditya confirmed Sunil has
an NVIDIA server and asked for runnable server code. Codex implemented the loader
and server handoff without recreating forecasting heads or training loops.

Used shell/file tools, uv, pytest, NumPy, PyAV, PyArrow, Pillow, Hugging Face Hub,
and optional torch/torchvision/Transformers. Browsed primary Meta, LIBERO,
Hugging Face, and LeRobot docs and inspected exact upstream source/metadata.
Downloaded a hash-verified 3 MiB hf-libero wheel for source inspection only; did
not install the simulator on Mac. No subagents or remote server access used.

Implemented episode manifests, direct LeRobot v3 metadata import, bounded and
revision-pinned downloads, PTS-aware causal video sampling, NumPy and optional
PyTorch batching, future target masks, frozen V-JEPA feature caching, an
inspection CLI, and Linux simulator/policy commands. Server dependencies use an
isolated project/lock with a pinned LeRobot Git revision. Added core and optional
CPU encoder CI modes, usage docs, and a server runbook. Kept generated data,
weights/caches, and outputs outside Git. Left the pre-existing .DS_Store change
untouched. The original synthetic dataset code/logs remain unchanged.

## Agent failures and corrections

- Initially guessed a legacy LeRobot environment module URL; upstream returned
  404. Inspected the actual pinned environment factory/config/evaluation source
  instead of implementing against the guessed path.
- The first server lock inherited the root CPU-only torch source. This would
  have disabled CUDA on the GPU server. Lockfile inspection caught it before any
  server run. Added mutually exclusive `encoder`/`encoder-cpu` extras with sources
  scoped to the CPU extra, regenerated both locks using uv, and verified server
  torch resolves to PyPI with CUDA packages. A static regression test checks it.
- One apply_patch command omitted `src/cv_final_project` in its absolute targets;
  the tool rejected it without editing files. Corrected the targets and applied
  the patch successfully.
- Source inspection found hf-libero 0.1.5 bundles BDDL but not scene assets; its
  default asset helper uses an unversioned cache. Added explicit asset revision
  resolution, an immutable Hub snapshot, run-local config copying, and a small
  subprocess bootstrap binding that snapshot before upstream policy evaluation.
  Tests mock the network/package boundary to check pinning and that external
  configs remain unchanged. Real simulator execution is still unverified.
- A CLI help invocation requested the encoder extra during a core-only
  environment transition; its temporary cache lacked optional wheels and DNS
  access was blocked. The help check was rerun with --no-sync after core tests;
  optional tools were then restored sequentially from the reviewed cache.
- PyArrow printed sandbox CPU-info/sysctl warnings while reading actual metadata;
  reads completed and all real-window checks passed. No failed test run is
  claimed as successful. The implementation tests completed without a failing
  assertion during this session; this does not establish absence of latent bugs.

## Human diagnosis and implementation

Aditya and Sunil supplied the task direction and source links. Sunil's quoted
agent chat provided candidate tasks and policy options; its reported durations,
hardware feasibility, and previous runs were not treated as our measurements.
Aditya clarified the division of labor and availability of a server. No human
review, manual implementation, simulator diagnosis, or server run of this change
is recorded yet. Source/shape checks and preview inspection below were performed
by the agent, not a human.

## Verification and evidence

Local environment: November 22, 2026, macOS arm64, Python 3.12.14; NumPy 2.5.3,
PyAV 15.1.0, PyArrow 23.0.1, huggingface-hub 1.33.0; optional torch 2.15.0,
torchvision 0.29.2, Transformers 5.22.2. CPU tensors/models explicitly selected.

- Initial CPU suite completed with 65 passes; optional real-Transformers API
  checks completed with six passes. Additional safeguards were added afterward.
- `uv sync --locked --dev` removed all optional torch/Transformers packages;
  `UV_CACHE_DIR=/private/tmp/cv-uv-cache make test PYTEST_ARGS=-q` then passed
  **67 tests with two intentional optional skips** in 0.74 seconds, before the
  final asset-binding tests were added. This verifies core-only installation.
- The optional environment was restored with `uv sync --locked --dev --extra
  encoder-cpu`. Final `UV_CACHE_DIR=/private/tmp/cv-uv-cache make test-encoder
  PYTEST_ARGS=-q`: **77 passed in 3.86 seconds**, with CUDA hidden and without
  downloaded weights or external data in the tests. A subsequent clean core-only
  sync and `make test PYTEST_ARGS=-q` passed **69 tests with two optional skips
  in 0.68 seconds**. The optional CPU encoder environment was restored afterward.
- Unit checks generate tiny real FFV1/H.264 videos and v3-like Parquet tables in
  tmp_path. They cover shared-video offsets, presentation timestamp seeking,
  preceding-frame selection, episode boundaries, masks/zero padding, time units,
  split IDs, invalid inputs, NumPy/CPU-torch batching, config/CLI behavior,
  no-overwrite rules, feature cache separation, and pinned/budgeted download logic
  using a mocked network. Policy commands and asset bootstrap are tested without
  importing an actual simulator.
- A real Transformers VJEPA2VideoProcessor and tiny randomly initialized
  VJEPA2Model ran on CPU, returning finite [1,16] features. This verifies the
  processor/get_vision_features interface, not pretrained semantic performance.
  Frozen parameters, eval behavior, token pooling, chunking, and pre-download
  CUDA rejection are also checked.
- Real-data command: `uv run --locked python -m cv_final_project.video fetch
  --root datasets/libero-loader-smoke --output
  outputs/libero-loader-smoke/episodes.json --episode-ids 0
  --max-download-mb 512` succeeded. Revision is
  `551d7d86f25edd0ffeda8b60053c15438cfd1d6a`; local footprint was 364 MiB due to
  the selected camera's shared video. No pretrained weights were downloaded.
- `video inspect` with configs/video/libero-vjepa.json decoded episode 0, a real
  214-frame / 10-fps two-mug/two-plate demonstration. Produced nine windows and
  shapes [1,2,3,64,256,256] observed and [1,3,3,64,256,256] future; the first
  three target masks are true. Agent visually inspected observed-preview.png.
- Imported episode 1 from the same downloaded files, 284 frames beginning at
  21.4 seconds in the shared video. Independently decoded all nine + thirteen
  windows (22 total), checking input shapes and that valid future target starts
  are strictly after each cutoff. Commands/reports/previews remain in ignored
  outputs/libero-loader-smoke/.
- `uv lock --check --offline` and `uv lock --project server --check --offline`
  succeeded: 68 root packages / 148 server packages resolved. Server torch is
  2.15.0 from PyPI with CUDA runtime dependencies; hf-libero is locked to 0.1.5
  and LeRobot to e5be0c16be1df4ae004abb4167842a7456c4cd54.
- `git diff --check` passed. CI was configured; no remote result was available
  during implementation. Publication/CI outcomes are recorded below as available.
- Before publication, fetched origin and checked existing PRs. PR #5 already
  contains the prerequisite synthetic dataset; this PR targets that branch so
  the review contains only the video pipeline/server handoff. The unrelated
  tracked .DS_Store modification is intentionally excluded from commits.
- Committed implementation as a5c8d40, pushed the new branch, and opened PR #6
  using the repository template with the agent-log link and pending server
  validation clearly listed. No merge performed. CI status is available on the
  PR; no remote CI pass is claimed in this record.

## Remaining limitations

Linux/CUDA installation, EGL rendering, actual BDDL environment execution,
pretrained V-JEPA on real clips, and pretrained policy compatibility/rollouts
must be verified on Sunil's server. No GPU success, robot-task success, throughput,
fit, event labels, or model-quality results are claimed. The CUDA 13 runtime lock
requires a compatible driver; no driver modifications or server access automated.

The asset bootstrap binds a private cache in pinned hf-libero; upgrades need API
review. Asset/checkpoint access may require server downloads/authentication.
Policy recording uses one episode/process to avoid the inspected upstream
recorder's reuse of output directories across batches; policy reload overhead
is accepted for first integration checks.

Only LeRobot v3.0 constant-rate videos with complete contiguous frame tables are
supported. Default 64-frame clips span 6.3 seconds at 10 fps; future offsets refer
to the start of full target clips, not point labels. Short episodes can lack
future targets and require loss masking. No event timing is inferred from task
success or arm state. Split assignment in examples is a smoke convention; the
experimental episode/task split strategy belongs to part 3. Avoid overlapping-
window leakage across separately imported manifests.
