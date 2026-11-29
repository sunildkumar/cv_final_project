# S5 training-duration follow-up

The balanced 2× configurations were refit from the same seed. Training ran for up to 120 epochs, with earlier stopping after sustained train/validation divergence. Each fit's checkpoint minimizes validation mean Euclidean XY error.
Each fit used Adam at learning rate 0.001, up to 120 epochs, batch size 128, and seed 2026.

- Plan SHA-256 `45a4e4282ce82586ee97c60b86fa28fe1a5deaaecedd5cad6123841c0b12a999`
- Source manifest SHA-256 `7fb34d4b53e60fabf6e64be90237b938040b964ce02c77656b835d54bf736ccb`
- Cache manifest SHA-256 `980c03baa3abd942da651b9f7f978dd6f1a25e05fae1a164470992939402dd01`

| Architecture | Variant | Width | Depth | Parameters | Validation error (px) | Selected | Fit |
| --- | --- | ---: | ---: | ---: | ---: | :---: | --- |
| Current clip MLP (M1) | long2x | 208 | 3 | 302,610 | 1.4761 | Yes | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/bayr8k39) |
| Causal GRU (M2) | long2x | 344 | 3 | 2,838,690 | 1.5523 | Yes | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/g82mi0e7) |
| Future embedding GRU (M3) | long2x | 344 | 3 | 3,014,946 | 1.6391 | Yes | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/2w1ttz1a) |
| Causal transformer (M4) | long2x | 168 | 5 | 1,321,826 | 2.3452 | Yes | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/fuc7z831) |

## Validation comparison by training duration

Archived balanced selection SHA-256 `eba016c8abef5bd643afff7c228b989c946cdf2902f7db3e501ba778e784ab21`

| Architecture | Epochs completed | Stop | Prefix coverage | Prefix best (px) | Full run best (px) | Full minus prefix (px) | Archived 60-epoch best (px) | Full minus archived (px) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current clip MLP (M1) | 120 | epoch_budget | 60/60 | 1.8118 (epoch 53) | 1.4761 (epoch 101) | -0.3357 | 1.8118 | -0.3357 |
| Causal GRU (M2) | 120 | epoch_budget | 60/60 | 1.7523 (epoch 52) | 1.5523 (epoch 110) | -0.2000 | 1.7523 | -0.2000 |
| Future embedding GRU (M3) | 120 | epoch_budget | 60/60 | 1.7916 (epoch 58) | 1.6391 (epoch 117) | -0.1526 | 1.7916 | -0.1526 |
| Causal transformer (M4) | 120 | epoch_budget | 60/60 | 3.3387 (epoch 44) | 2.3452 (epoch 114) | -0.9935 | 3.3387 | -0.9935 |

| Architecture | Compared epochs | Max absolute train difference (px) | Max absolute validation difference (px) |
| --- | ---: | ---: | ---: |
| Current clip MLP (M1) | 60 | 0 | 0 |
| Causal GRU (M2) | 60 | 0 | 0 |
| Future embedding GRU (M3) | 60 | 0 | 0 |
| Causal transformer (M4) | 60 | 0 | 0 |

## Held-out results

| Architecture | Variant | Test error (px) | Test | Checkpoint SHA-256 |
| --- | --- | ---: | --- | --- |
| Current clip MLP (M1) | long2x | 1.4751 | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/z150kldd) | `138c4791d01234597325b806ee7e85e79e0a18308ba080f1828f3a5f900d8571` |
| Causal GRU (M2) | long2x | 1.5459 | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/70d90ge6) | `46f2dcea9e88031714bc2393a06cbbc83520c4c0a4dff7320fc93f584ff42164` |
| Future embedding GRU (M3) | long2x | 1.6701 | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/14t6mr3a) | `16a35bc76802954baa1ce2b903e2ca9826cc7a6597f866159d07f10d07e0ab02` |
| Causal transformer (M4) | long2x | 2.3274 | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/2y02scr8) | `e3aa32df6228ab31a24714b708344094ce6e917bbdda1c1b7c1b054b1a43ee4c` |

## Reproduce

Use the [frozen run plan](s5-extended-training-plan.json), commit
`4f562da419501a9e37f2fb61bc82bbc1e6048708`, and the locked CUDA training
environment on floodcity. Set a fresh output root in a copy of the plan and
compute its SHA-256. Load the authorized W&B credential and launch one
worker per assigned A100.

```bash
training/run_size_ablation_worker.sh "$PLAN" "$PLAN_SHA" "$ARCH"
```

After all four workers succeed, run the selection auditor with the archived
balanced fits and selection from [PR #24](https://github.com/sunildkumar/cv_final_project/pull/24).
It verifies the current checkpoint identities, replays the stopping rule,
and compares the overlapping curves with the archive. Pass its frozen
selection to the test launcher.

```bash
uv run --project training --locked --offline --no-sync --extra cu128 python \
  -m cv_final_project.synthetic_capacity_report select-long2x --plan "$PLAN" \
  --expected-plan-sha256 "$PLAN_SHA" --output-dir "$PRETEST_DIR" \
  --scaled-selection "$SCALED_SELECTION" --expected-scaled-selection-sha256 "$SCALED_SHA" \
  --scaled-fit-root "$SCALED_FITS"
training/run_size_ablation_tests.sh "$PLAN" "$PLAN_SHA" "$SELECTION" "$SELECTION_SHA" "$TEST_ROOT"
uv run --project training --locked --offline --no-sync --extra cu128 python \
  -m cv_final_project.synthetic_capacity_report report --selection "$SELECTION" \
  --expected-selection-sha256 "$SELECTION_SHA" --fit-root "$FIT_ROOT" \
  --test-root "$TEST_ROOT" --source-manifest "$SOURCE_MANIFEST" --output "$REPORT"
```

The artifacts are under `~/cv_final_project/outputs/s5-long2x.xmiTJt` on
floodcity. The comparison uses one seed and the previously used S5 test split.
