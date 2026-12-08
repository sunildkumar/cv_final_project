# 2026-12-08 — Task 3; streaming training

[PR 43](https://github.com/sunildkumar/cv_final_project/pull/43)

## Work and tooling

Codex implemented the trajectory cache interface, Lightning fitting, W&B
tracking and validation-selected evaluation. The model agent provided the
streaming backbone API in PR #42. The orchestrator coordinated the manifest
and experiment design.

## Agent failures and corrections

An initial draft verified the manifest but did not compare NPZ payload hashes
to the cache writer's sha256 field. Added that check after coordinating with
the cache agent. The first Lightning smoke warned about a nonempty checkpoint
directory. Moved checkpoints to their own subdirectory and retested. A preliminary CSV audit read float32 clock scores as
float64, shifting threshold ties. Restoring the recorded precision reproduced
the saved decisions and metrics.

## Human diagnosis and implementation

Sunil identified the limitations of resetting state between overlapping
windows and chose one Task 3 experiment using full training labels. No human
implementation or review of this patch is recorded yet.

## Verification and evidence

- make test PYTEST_ARGS=-q passed 182 tests with 28 skipped.
- uv run --project training --locked --extra cpu pytest -q tests/test_task3_train.py
  passed four tests including Lightning fit, checkpoint reload and frozen test
  evaluation with the held-out cache unavailable during fitting.
- Additional local CPU wiring checks used the same synthetic fixture for two
  epochs with width eight across four video backbones and weights zero and
  one. All eight fit/test paths completed. The classification MLP used W&B
  offline. These are software checks with synthetic feature arrays.

- Added a frozen production matrix and paired-manifest checks. The expanded
  default suite passed 183 tests with 28 skipped. W&B project read access was
  verified on the server.
- See [training qualification](../experiments/task3-training-qualification.md)
  for CUDA checks on real calibration caches and reproduction instructions.
- After the collection audit and paired-cache checks passed, the training
  agent ran all nine production fits on leased Bumbershoot GPUs. The agent
  froze all checkpoint selections before opening held-out predictions, checked
  the event reconstruction independently and computed scene-paired bootstrap
  intervals. See the [production report](../experiments/task3-streaming-production.md)
  for exact inputs, commands, W&B links and results. Verified all 18 finished
  W&B summaries against local metrics within 1e-6 tolerance.

## Remaining limitations

All nine fits use one seed on one task. No independent human review is recorded.
