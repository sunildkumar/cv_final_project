# 2026-12-09 — Bottle rollout scale

PR pending.

## Work and tooling

The rollout agent read the original experiment, implemented the finite
dispatch and streaming audits, and uses the existing CUDA/EGL lease and
dedicated remote checkout for collection. The campaign lead coordinated the
overall experiment and the separate feature-cache and fitting work.

## Agent failures and corrections

No collection or audit result is recorded yet.

## Human diagnosis and implementation

No human code review or implementation is recorded for this PR.

## Verification and evidence

- `make test PYTEST_ARGS=-q` reported 216 passed and 27 skipped locally.
- Python bytecode compilation, shell syntax and `git diff --check` passed.
- Shared runtime lock and source checks completed. The approved five physical
  GPUs matched the original UUIDs and were idle at preflight.
- [Experiment plan, runtime and evidence](../experiments/goal2-bottle-scale.md)

## Remaining limitations

GPU smoke, scaled collection, raw artifact audits, and release receipts are
pending. The simulator neighborhood and hardware-dependent rollout limitations
remain those of the original collection.
