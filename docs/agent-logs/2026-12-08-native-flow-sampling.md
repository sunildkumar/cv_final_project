# 2026-12-08 — Native flow sampling

## Work and tooling

Codex inspected the deployed LeRobot pi0 policy and implemented a scaled
initial draw for each newly predicted action chunk. The collection agent
owns the simulator launcher, paired seed assignments and receipts.

## Agent failures and corrections

An initial file search found the Transformers implementation. Inspection
of the installed LeRobot implementation established the actual queue,
padded shape, state device and keyword API before coding.

## Human diagnosis and implementation

The user requested more varied trajectories. No human verification of
the sampler is recorded.

## Verification and evidence

`uv run --locked --extra encoder-cpu pytest -q tests/test_libero_collection_runtime.py`
passed both tests. A CPU policy fixture verifies paired draws, independent
seeding, cached actions, scale-one equivalence and invalid scales. This
fixture alone cannot validate the real policy. Live qualification and
pilot results will be documented separately.
