# 2026-12-09 — Bottle rollout scale

PR: [#79](https://github.com/sunildkumar/cv_final_project/pull/79).

## Work and tooling

The rollout agent read the original experiment, implemented the finite
dispatch and streaming audits, and uses the existing CUDA/EGL lease and
dedicated remote checkout for collection. The campaign lead coordinated the
overall experiment and the separate feature-cache and fitting work.

## Agent failures and corrections

Both initial smoke launches failed before runtime admission because the agent
forced Hugging Face offline mode. The pinned LeRobot asset lookup needs the
Hub revision API despite the cached model and assets. The retry removes the
extra offline override and retains the same immutable data and model pins.
Failure receipts and logs are retained under `failed-smoke-offline/`.
The initial sealer used symlinked scene directories. The cache implementation
resolves paths before enforcing its manifest-root boundary. Production seals
materialize hardlinked files inside the manifest tree so that audited rows work
through that boundary.

## Human diagnosis and implementation

No human code review or implementation is recorded for this PR.

## Verification and evidence

- `make test PYTEST_ARGS=-q` reported 221 passed and 27 skipped locally.
- Python bytecode compilation, shell syntax and `git diff --check` passed.
- Shared runtime lock and source checks completed. The approved five physical
  GPUs matched the original UUIDs and were idle at preflight.
- Original physical reset audit verified all 203 original references.
- Three hardware smokes completed and passed all 15 raw telemetry,
  video and label checks. A hardlink replay verified all five sample
  paths remained inside the consumer manifest root.
- All 40 added training parts passed the raw audit. The final verification
  bound 560 starts, 2,800 attempts, 1,214 eligible episodes and five matching
  admission/completion pairs to the pinned plan.
- All 12 fresh held-out parts passed raw audit. The count-only audit bound
  150 starts and 750 attempts to three matching worker receipt pairs. The
  global replay checked 916 group IDs, seeds and realized/physical reset hashes
  for overlap. A separate release check verified both locks and zero live
  compute processes on each of the three BS1 boards.
- GitHub Actions passed the core, hub and encoder CPU jobs and GitGuardian.
- [Experiment plan, runtime and evidence](../experiments/goal2-bottle-scale.md)

## Remaining limitations

The held-out groups share the original simulator anchor neighborhood. All fresh
held-out groups ran on RTX 3090 devices. Reserved model scoring belongs to the
downstream forecasting evaluation. The simulator neighborhood and hardware-dependent rollout limitations
remain those of the original collection.
