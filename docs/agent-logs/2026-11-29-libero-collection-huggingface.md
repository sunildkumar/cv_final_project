# 2026-11-29 — LIBERO collection; Huggingface

PR: https://github.com/sunildkumar/cv_final_project/pull/29

## Work and tooling

Aditya requested code and a PR for Sunil's GPU agent to generate roughly 1,000
LIBERO videos including failures and publish them on Hugging Face. Codex built
a bounded collection plan, pinned LeRobot inference adapter, intervention and
outcome ledger, resume/verification path, portable VideoFolder release, native
HF Dataset validation, censored forecast-label sidecars, and upload command.
The runbook describes pilot, full collection, existing V-JEPA encoding, labels,
publication and reporting. No subagents or GPU/server jobs were used.

Tools: shell/Git/GitHub CLI, uv, pytest, NumPy, PyAV, Hugging Face Hub/Datasets,
primary upstream source/docs, and the project research GPU orchestration skill.
The supplied credentials were stored in the ignored local `.env` with mode 0600;
no secret values belong in this record or the PR. Aditya explicitly selected a
public dataset under the token's account. The account lookup returned
`aditya-jain`; the dataset destination was created through the Hub API. W&B's
API confirmed creation of `cv-final-project/libero-forecasting` on api.wandb.ai.
Neither action establishes a completed collection or a training run.

## Agent failures and corrections

- The first local credential-storage command could not initialize uv's default
  cache under sandbox restrictions. Repeated it with an allowed temporary cache;
  no credentials were printed. The local `.env` is ignored.
- A guessed upstream `envs/libero.py` URL returned 404. Inspected the pinned tree
  and found the actual simulator adapter under `sim/integrations/libero.py`.
- The first focused suite had 25 passes and two failures: repo-ID validation
  accepted `../x`, and labeling incorrectly expected `cutoff_seconds` directly
  in cache window metadata. Rejected dot path components, derived cutoff from
  recorded window geometry, and checked it against actual NPZ identity/timing.
  Subsequent focused checks passed. These were agent implementation mistakes,
  not simulator/model evidence.
- A full suite run in the existing optional environment hit two environment
  restrictions: the native Dataset fixture used the global HF cache path and
  the existing DataLoader worker could not create a shared-memory socket. The
  new fixture now passes a temporary cache directory. The worker test was rerun
  outside the socket-restricted sandbox, without changing or skipping it.
- An offline optional dependency restore using a temporary uv cache could not
  find the cached Torch wheel. Restored the extras using the normal uv cache;
  only missing package dependencies were downloaded, not models or datasets.

## Human diagnosis and implementation

Aditya supplied the goal, credentials, public-dataset choice and CPU-only local
constraint; Sunil will execute GPU qualification/collection. No human code
implementation, manual video review or simulator diagnosis has occurred here.

## Verification and evidence

- Focused CPU tests initially passed 28 checks after the corrections, including
  a mocked runtime loop using actual CPU tensors and actual tiny H.264 videos.
- Producer-to-consumer fixtures invoke the existing video cache writer with a
  fake width-5 encoder and then the real LIBERO embedding reader/target sidecar.
  Tests distinguish success from unsuccessful horizons and censored tails.
- Native `datasets.Dataset` / `datasets.Video(decode=False)` loading of a tiny
  local VideoFolder release passed without network or pretrained models.
- Full optional CPU suite with `CUDA_VISIBLE_DEVICES='' HF_DATASETS_OFFLINE=1
  WANDB_MODE=disabled uv run --locked --offline --extra encoder-cpu --extra hub
  pytest -q`: **297 passed, one optional Lightning skip in 14.70 s**. This ran
  outside the socket-restricted sandbox; no weights/data downloads or GPUs.
- Isolated core-only environment: `uv sync --locked --dev`, then `make test
  PYTEST_ARGS=-q`: **158 passed, 17 optional skips in 10.37 s**. Optional packages
  in the main development environment do not stand in for this check.
- All four lockfiles passed `uv 0.11.17 lock --check --offline`. Locks were
  regenerated with uv, not hand-edited. No package versions changed in server,
  training or encoder locks; only dependency metadata/marker normalization did.
  The root optional `hub` extra resolves Datasets 4.8.5 and constrains fsspec
  from 2026.9.0 to 2026.2.0. Core and optional interfaces passed with that version.
- Shell syntax, CLI help and `git diff --check` passed. The full-suite result
  above predates a small error-ledger retention addition; focused and isolated
  Hub checks after that addition are recorded in the publication update.
- Final focused collection/runtime suite: **31 passed**. The new isolated CI
  Hub mode (Datasets present, PyTorch absent): **29 passed, one optional PyTorch
  skip in 3.83 s**. CI now includes this Hub mode alongside core and encoder.
- No GPU benchmark or real collection experiment was performed, so there is no
  new experiment report or measured LIBERO failure rate in this implementation PR.
- Published implementation commit `8e8428c` on `codex/libero-hf-collection` and
  opened PR #29 against main with motivations, exact server steps and qualification
  limits. This follow-up records the actual PR link. No merge or server dispatch
  was performed. Remote CI results are not claimed here.

## Remaining limitations

Linux/EGL, the pinned pi0 checkpoint/processors, server CUDA 13/driver alignment,
real policy success/failure behavior, throughput, failure quotas, meaningful
pre-event coverage, pretrained robot-video embeddings and remote Hub loading
are unverified locally. There are no newly generated real LIBERO trajectories
or actual rollout measurements. CPU mocks prove control/data contracts only.
The corpus intentionally selects outcomes and interventions may create visual
shortcuts; evaluate natural/induced strata separately. Event-label semantics
are task success within a horizon, not an invented pointwise failure event.
