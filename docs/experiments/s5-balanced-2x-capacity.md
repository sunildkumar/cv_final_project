# S5 approximately doubled parameter follow-up

Each architecture used a prespecified wider and deeper configuration targeting twice the trainable parameters of its best earlier validation configuration. Each fit's checkpoint minimizes validation mean Euclidean XY error.
Each fit used Adam at learning rate 0.001, 60 epochs, batch size 128, and seed 2026.

- Plan SHA-256 `972c765a43fdfefc66764778cab90ba408ab7832aaa30ed351988e49b786b8d8`
- Source manifest SHA-256 `7fb34d4b53e60fabf6e64be90237b938040b964ce02c77656b835d54bf736ccb`
- Cache manifest SHA-256 `980c03baa3abd942da651b9f7f978dd6f1a25e05fae1a164470992939402dd01`

| Architecture | Variant | Width | Depth | Parameters | Validation error (px) | Selected | Fit |
| --- | --- | ---: | ---: | ---: | ---: | :---: | --- |
| Current clip MLP (M1) | scaled2x | 208 | 3 | 302,610 | 1.8118 | Yes | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/cth6vibk) |
| Causal GRU (M2) | scaled2x | 344 | 3 | 2,838,690 | 1.7523 | Yes | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/bgm90mau) |
| Future embedding GRU (M3) | scaled2x | 344 | 3 | 3,014,946 | 1.7916 | Yes | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/kriogcdn) |
| Causal transformer (M4) | scaled2x | 168 | 5 | 1,321,826 | 3.3387 | Yes | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/0ajgjha0) |

## Comparison with the prior validation best

Prior ablation selection SHA-256 `17715253a345fb2cbb47965ca195a7b1e687fe581e247783d4574a1d42755cda`
Joint selection SHA-256 `8695056746407a684e6d78ffcf41798631cd1b2b19bb118fe1df41e4e86fcd08`

| Architecture | Prior variant | Prior parameters | Parameter ratio | Prior validation (px) | Scaled minus prior (px) |
| --- | --- | ---: | ---: | ---: | ---: |
| Current clip MLP (M1) | deep | 150,018 | 2.017× | 1.6767 | +0.1350 |
| Causal GRU (M2) | joint | 1,379,842 | 2.057× | 1.7363 | +0.0160 |
| Future embedding GRU (M3) | joint | 1,544,834 | 1.952× | 1.8757 | -0.0841 |
| Causal transformer (M4) | deep | 669,826 | 1.973× | 2.9638 | +0.3750 |

## Held-out results

| Architecture | Variant | Test error (px) | Test | Checkpoint SHA-256 |
| --- | --- | ---: | --- | --- |
| Current clip MLP (M1) | scaled2x | 1.8616 | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/vmqwdd5j) | `2b57d4ead57798767c0b7c981f82c282c9e83daf7e8e20dadf2637160cafefe9` |
| Causal GRU (M2) | scaled2x | 1.7396 | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/fdnfbdq0) | `106586ea9a092acbaa9df4cd307b3d6b6d1d9bcb0c7aca2f90cf43780137f269` |
| Future embedding GRU (M3) | scaled2x | 1.8282 | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/wg2iimt1) | `b0f3d8928da15e1bdf37c6ad4b9e0c4212096710c3dc7742577c541887ecfb30` |
| Causal transformer (M4) | scaled2x | 3.3268 | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/uol1zwg6) | `54e6d53f375610b330a6c605ac74005453ded1264785646874d8d41216087206` |

## Reproduce

Use the [frozen plan](s5-balanced-2x-capacity-plan.json), execution commit
`5778c4ae02421b88fcfe3772e2058aeea44dfa9c` and prepared locked CUDA training
environment on floodcity. Set a fresh output root in a copy of the plan,
compute its SHA-256, and load the authorized project W&B credential. Launch
one worker per assigned A100.

```bash
training/run_size_ablation_worker.sh "$PLAN" "$PLAN_SHA" "$ARCH"
```

After all fits pass, bind the evaluation set with both previous selection
artifacts and their SHA-256 values from the plan.

```bash
uv run --project training --locked --offline --no-sync --extra cu128 python \
  -m cv_final_project.synthetic_capacity_report select-scaled2x --plan "$PLAN" \
  --expected-plan-sha256 "$PLAN_SHA" --output-dir "$PRETEST_DIR" \
  --prior-selection "$PRIOR_SELECTION" --expected-prior-selection-sha256 "$PRIOR_SHA" \
  --joint-selection "$JOINT_SELECTION" --expected-joint-selection-sha256 "$JOINT_SHA"
training/run_size_ablation_tests.sh "$PLAN" "$PLAN_SHA" "$SELECTION" "$SELECTION_SHA" "$TEST_ROOT"
uv run --project training --locked --offline --no-sync --extra cu128 python \
  -m cv_final_project.synthetic_capacity_report report --selection "$SELECTION" \
  --expected-selection-sha256 "$SELECTION_SHA" --fit-root "$FIT_ROOT" \
  --test-root "$TEST_ROOT" --source-manifest "$SOURCE_MANIFEST" --output "$REPORT"
```

Run artifacts are under `~/cv_final_project/outputs/s5-balanced-2x.efro3x`
on floodcity. The comparison uses one seed and the same synthetic test set as
the earlier S5 studies.
