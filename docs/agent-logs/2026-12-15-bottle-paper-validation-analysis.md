# 2026-12-15 — Bottle paper; Validation analysis

PR [#94](https://github.com/sunildkumar/cv_final_project/pull/94).

## Work and tooling

The owner requested validation-only overnight execution through the parent
Codex agent. The analysis agent froze the method from PR #91, developed the
analysis and renderer in an isolated Git worktree, and reused archived
development checkpoints and evidence. The agent ran the numerical replay
with uv and PyTorch on two BS2 CPU threads and generated review visuals
using single-threaded FFmpeg. Other campaign agents owned the supervised
fits and Qwen experiments. This PR has no new fitting, tracking upload,
GPU allocation, collection, scaling or test access.

## Agent failures and corrections

The initial local GitHub SSH push failed public-key authentication. The agent
transferred the committed objects in a Git bundle to BS2 and pushed with the
server's existing GitHub HTTPS credential helper. The first replay startup
raced the detached checkout; the replay started after checkout verification.
The first qualitative invocation passed relative paths into a launcher that
changed directories. The retry used absolute paths and completed. The
initial local test command hit a protected uv cache. With a writable cache,
the sandboxed suite had one multiprocessing failure from restricted
`torch_shm_manager`; the permissions-enabled rerun passed.

The first contact sheet clipped long titles at the right margin. The
renderer now wraps predictions onto their own line. The first plot command
could not resolve its pinned package from offline registry metadata. The
same Matplotlib version was already installed in a cached environment and
rendered both figures without installing packages.

## Human diagnosis and implementation

No manual review, diagnosis or adjudication is recorded for this PR.
Two teammate reviews of the prepared score-blind cohort remain outstanding.

## Verification and evidence

Four focused tests passed locally. The full encoder-capable local
`make test PYTEST_ARGS="-q"` run passed 646 tests with nine skips. Synthetic
coverage includes the consecutive-grid requirement, exact 2 s warning
boundary, censoring, assessment landmarks, and scene-distinct selection.
The production CPU run exited zero from `13e020b`, checked saved scores
and MSE at every seed, and matched 1,429 validation keys. An independent
calculation reconstructed all 1,800 first-alert outcomes from the saved
probabilities, including three primary-point alerts exactly at the 2 s
boundary. All 13 blinded videos matched their planned length and 20 Hz rate.
See the [warning study](../experiments/bottle-paper-warning.md),
[error study](../experiments/bottle-paper-embedding-error.md),
[subtype study](../experiments/bottle-paper-subtypes.md), and
[qualitative study](../experiments/bottle-paper-cases.md).

## Remaining limitations

Exploratory reused-validation results condition on fixed checkpoints,
current event definitions, and selected thresholds. Rare subtypes have
insufficient support for general claims. No independently reviewed visible
onset or onset-relative lead time is currently available. Holdout access
requires PAPER-07 authorization.

The scientific QA found that the original blind reproduction omitted the
post-render return instructions and portable archive. The generator now
writes both and seals an explicit ZIP allowlist with SHA-256. The BS2
rerender reproduced the analyst enrollment map exactly, verified all 17
review file names and the ZIP digest, and kept the map outside the packet.
