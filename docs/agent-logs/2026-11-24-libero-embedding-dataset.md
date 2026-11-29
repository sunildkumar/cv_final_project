# 2026-11-24 — LIBERO embeddings; Dataset

PR: https://github.com/sunildkumar/cv_final_project/pull/20

Implementation on `codex/libero-embedding-dataset` from main 3579703. Aditya
requested publication on November 25, 2026. The log retains its November 24
creation date per the repository naming convention.

## Work and tooling

Aditya requested a PyTorch Dataset for saved LIBERO embeddings and thin standard
DataLoader construction, following Sunil's synthetic dataset pattern. Codex
implemented a label-free common cache reader and a source-validated LIBERO
adapter. Existing synthetic training code, model definitions, and running server
work are outside this change. Tools: Git, shell/file tools, uv, NumPy, PyTorch,
and pytest. No subagents used or GPU/server jobs launched.

## Agent failures and corrections

- The first 18 focused checks passed. Adding a one-worker comparison exposed a
  sandbox limitation: torch_shm_manager could not create its local shared-memory
  socket (Operation not permitted). The full sandbox run likewise failed only
  this worker check. A reviewed execution outside the sandbox passed the worker
  comparison and the rest of the suite. No skip or code workaround hides it.
- Review identified that reusing the older frame-alignment tolerance alone could
  round a very small positive future gap to zero or overflow huge frame offsets.
  The new adapter requires positive representable aligned frame gaps; two
  regression cases cover these conditions. The existing producer is unchanged.
- Review also caught that a one-shot iterable of cache paths could be consumed
  by the first split constructor. Factories now normalize it once, and the
  multi-manifest test supplies a generator explicitly.

## Human diagnosis and implementation

Sunil suggested separate PyTorch dataset classes sharing the standard DataLoader
pattern. Aditya authorized implementation. No human code implementation or
review of this change is recorded yet.

## Verification and evidence

Completed on November 24, 2026, macOS arm64, Python 3.12.14, NumPy 2.5.3,
PyTorch 2.15.0. No network, downloaded weights/data, GPU, or simulator was used
by the new tests. A fake encoder intentionally produces width-5 embeddings.

- Final `CUDA_VISIBLE_DEVICES='' uv run --locked --offline --extra encoder-cpu
  pytest -q -rs` outside the socket-restricted sandbox: **245 passed, 1 skipped
  in 11.00 seconds**. The skip is the existing Lightning training module because
  Lightning is not installed in the root encoder environment.
- Core-only `uv sync --locked --offline --dev`, followed by
  `UV_CACHE_DIR=/private/tmp/cv-uv-cache make test PYTEST_ARGS=-q`:
  **112 passed, 11 optional skips in 2.44 seconds**. Restored the optional CPU
  environment afterward. No dependency declarations or lockfiles changed.
- Producer-to-reader tests run the actual LIBERO cache_features writer on four
  tiny generated video episodes and the actual paired synthetic export/folder
  cache writer, using a deterministic fake encoder. They verify shape/key
  compatibility, no implicit XY/event labels, metadata joins, optional targets,
  masks/zero padding, dtype/finiteness checks, and archived identity/timing.
- Removing the source video after caching does not prevent loading embeddings.
  Encoder call counts do not change when datasets/loaders read archives.
- Tests cover seeded train shuffling, ordered evaluation, final partial batches,
  task-held-out assignments, exact sidecar binding, episode grouping, overlapping
  shared-video intervals across splits, aliases, cache profile mixes, partial
  manifests, and generator inputs. One CPU worker and zero workers return the
  same seeded sample order. Sources, caches and sidecars reject invalid records
  instead of silently dropping samples or manufacturing targets.
- `uv lock --check --offline` and `git diff --check` passed. Source comparisons
  confirm the synthetic dataset/loader, folder embedder, frozen encoder,
  pyproject.toml and uv.lock are unchanged relative to the starting main commit.
- No remote server work, training, or new experiment result is claimed. The
  pre-existing .DS_Store change remains untouched and excluded from publication.
- Publication preparation on November 25: fetched origin and confirmed the
  implementation branch still starts at current main 3579703. No rebase or
  implementation changes were needed. CI outcomes will be reported only after
  an actual run; the local verification above is from November 24.
- Committed the implementation as 09f6ff0, pushed the new branch, and opened
  PR #20 against main using the repository template and agent-log link. No merge
  performed. This log-link update records the actual publication outcome; no
  remote CI pass is claimed here.

## Remaining limitations

Robotics event definitions and experimental split choices remain human decisions.
No model training, pretrained encoding, server changes, or new metrics claimed.
Target sidecars are optional; classification is not supervised until actual
annotations are supplied. Numeric labels are not normalized or interpreted.
The current synthetic training runner still expects target_xy and pixel metrics;
a robotics objective/runner adapter remains separate work.

Default collation requires consistent context/feature/target shapes within a
split. Strict require_future raises on all-masked examples; default mode retains
them for an explicitly masked loss. Old LIBERO manifests lack decoded-content
and NPZ-content digests, so identity/timing checks cannot establish authenticity
of deliberately rewritten finite embeddings or copied videos under unrelated
paths. No source-video reopen is performed to claim otherwise.
