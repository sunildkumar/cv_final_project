# Synthetic pilot training environment

Use this separate uv project for Lightning training and W&B logging. The
`cpu` extra uses standard macOS arm64 Torch wheels and the CPU-only PyTorch
index on Linux x86_64. The `cu128` extra is for Linux x86_64 and selects
PyTorch 2.11.0 with the CUDA 12.8 runtime, matching the separate encoder
environment's CUDA version. Select exactly one extra.

From the repository root, use the CPU environment for local, offline tests
after the initial dependency sync:

```sh
uv sync --project training --locked --extra cpu
CUDA_VISIBLE_DEVICES='' WANDB_MODE=disabled uv run --project training --locked --offline --extra cpu \
  pytest -q tests/test_model_*.py tests/test_synthetic_pilot_baselines.py tests/test_synthetic_train.py
```

From the checked-out repository root on the Linux GPU host, install and preflight
the CUDA environment:

```sh
uv sync --project training --locked --extra cu128
uv run --project training --locked --extra cu128 python -c \
  'import torch; assert torch.version.cuda == "12.8" and torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())'
```

Use the same `uv run --project training --locked --extra cu128` prefix for
approved train and evaluation commands. Load W&B credentials into the
environment only for runs that need authentication. The environment preflight
does not initialize W&B or run a training job.

## Fit and evaluate

Set the manifest paths and run parameters from the reviewed S5 protocol.
Both commands need fresh output directories. These examples assume the approved
GPU has been made visible by the server's lease holder. Use `--tracking online`
for the approved W&B run. The report also points to local CSV metrics.

```sh
uv run --project training --locked --no-sync --extra cu128 \
  python -m cv_final_project.synthetic_train fit \
  --source-manifest "$SOURCE_MANIFEST" --cache-manifest "$CACHE_MANIFEST" \
  --output "$FIT_OUTPUT" --device cuda:0 --tracking online \
  --model "$MODEL" --seed "$SEED" --epochs "$EPOCHS" \
  --learning-rate "$LEARNING_RATE" --batch-size "$BATCH_SIZE" --aux-weight "$AUX_WEIGHT"
```

The fit step saves the checkpoint with the lowest validation mean Euclidean XY
error in pixels. Once the protocol and checkpoint are frozen, evaluate that
checkpoint on test with a separate command.

```sh
uv run --project training --locked --no-sync --extra cu128 \
  python -m cv_final_project.synthetic_train test \
  --source-manifest "$SOURCE_MANIFEST" --cache-manifest "$CACHE_MANIFEST" \
  --fit-report "$FIT_OUTPUT/report.json" --output "$TEST_OUTPUT" \
  --device cuda:0 --tracking online
```

Training, validation, and test each record the total loss, normalized XY MSE,
mean Euclidean XY error in pixels, and sample count. The auxiliary model
also records masked future embedding MSE and its valid target count. Test
writes ordered per-example predictions for comparison and visualization.

### Stop on sustained overfitting

For a longer standalone fit, use `--epochs 120 --stop-on-overfit`. The
optional rule compares nonoverlapping five-epoch averages of train and
validation mean Euclidean XY error. The reference is the earlier block with
the lowest average validation error. Starting with the block ending at
epoch 40, three consecutive blocks must have at least 10% higher validation
error and at least 2% lower training error than the reference. A new best
validation block or a nonconfirming block resets the count.

The first possible early stop is epoch 50. The epoch limit still caps the run.
The checkpoint is chosen by the lowest single-epoch validation XY error.
The fit report and W&B summary record the stopping epoch and reason.

## Run the reviewed S5c comparison

Run from a clean checkout of the reviewed commit on floodcity. Use the prepared
training environment via `UV_PROJECT_ENVIRONMENT`. Confirm the previous cache
worker exited and its GPU lease was released before preparing the plan. Keep
the full cache, source dataset, and training environment unchanged during runs.

Create a reviewed JSON plan outside the repository's tracked files. Record:

- `schema_version` (1), `expected_commit`, `training_lock_sha256`, `gpu_uuid`,
  current `boot_id`, and a `lease_release_receipt` identifying the release.
- Absolute paths and SHA-256 pairs `source_manifest` and
  `source_manifest_sha256`, `cache_manifest` and `cache_manifest_sha256`, and
  `cache_pilot_report` and `cache_pilot_report_sha256`. The last path points to
  the completed full run's `cache-pilot.json`.
- `cache_model_revision` and `split_counts` of
  `{"train": 5000, "validation": 2500, "test": 2500}`.
- Fresh absolute `output_root` under an existing parent, `minimum_free_bytes`,
  `fit_timeout_seconds`, `test_timeout_seconds`, and `num_workers`.
- `seed: 2026`, `epochs: 20`, `batch_size: 128`, `learning_rate: 0.001`, and
  `aux_weight: 0.1`.
- `tracking` (`online` or explicitly reviewed `offline`) and `wandb_project`.

Pass the raw file hash from review as the last argument:

```sh
training/run_pilot.sh "$GPU_UUID" "$PLAN_JSON" "$REVIEWED_PLAN_SHA256"
```

The wrapper shares the cache worker's GPU lock and uses physical GPU 0 only.
The output holds admission and runtime evidence, one fit and one test directory
per model, and the validated fit-report and checkpoint hashes. Test payloads
are opened only after all four validation selections are bound. Failed runs
keep their outputs for inspection and need a new reviewed plan to retry.

## Continue after a running cache

Use the separate reviewed training checkout and the existing prepared training
environment. Set `CV_PILOT_SOURCE_SHA256` and `CV_PILOT_CACHE_COMMIT` to the
approved source digest and cache producer revision. The cache supervisor must
publish its numeric exit code in `CACHE_EXIT_FILE` by atomic rename. Set
`CAMPAIGN_ROOT` to a fresh directory under an existing output parent.

```sh
training/finish_pilot.sh "$GPU_UUID" "$TRAINING_COMMIT" "$SOURCE_MANIFEST" \
  "$FULL_CACHE_ROOT" "$CACHE_SUPERVISOR_PID" "$CACHE_EXIT_FILE" "$CAMPAIGN_ROOT" 43200
```

The continuation waits for a successful cache and a released lease. It audits
train and validation cache payloads, saves the exact training plan, and invokes
the guarded GPU launcher. It keeps W&B records offline. After the launcher
completes the fixed test evaluations, the continuation audits held-out cache
payloads, scores the two observed-video baselines, writes the comparison
report, and renders the fixed playback examples. The campaign's `status.json`
and `continuation.log` record progress and the exit stage.
