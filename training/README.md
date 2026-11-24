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
