# S5 joint width/depth follow-up

Each architecture used a prespecified joint increase in width and depth. Each fit's checkpoint minimizes validation mean Euclidean XY error.
Each fit used Adam at learning rate 0.001, 60 epochs, batch size 128, and seed 2026.

- Plan SHA-256 `a693cd44cf7aa69436a18f36a37d4a2770ed113d4fb64a6c5b07aedb2bdf46d3`
- Source manifest SHA-256 `7fb34d4b53e60fabf6e64be90237b938040b964ce02c77656b835d54bf736ccb`
- Cache manifest SHA-256 `980c03baa3abd942da651b9f7f978dd6f1a25e05fae1a164470992939402dd01`

| Architecture | Variant | Width | Depth | Parameters | Validation error (px) | Selected | Fit |
| --- | --- | ---: | ---: | ---: | ---: | :---: | --- |
| Current clip MLP (M1) | joint | 256 | 2 | 330,754 | 1.7665 | Yes | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/jyeyux7e) |
| Causal GRU (M2) | joint | 256 | 2 | 1,379,842 | 1.7363 | Yes | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/xae3cer9) |
| Future embedding GRU (M3) | joint | 256 | 2 | 1,544,834 | 1.8757 | Yes | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/ia26nd8a) |
| Causal transformer (M4) | joint | 256 | 4 | 2,388,226 | 3.4053 | Yes | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/7bh8qzoi) |

## Validation comparison with the prior ablation

Prior selection SHA-256 `17715253a345fb2cbb47965ca195a7b1e687fe581e247783d4574a1d42755cda`

| Architecture | Original (px) | Wide (px) | Deep (px) | Joint (px) | Joint minus prior best (px) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current clip MLP (M1) | 1.9322 | 2.0272 | 1.6767 | 1.7665 | +0.0898 |
| Causal GRU (M2) | 2.0113 | 1.9116 | 1.8492 | 1.7363 | -0.1129 |
| Future embedding GRU (M3) | 2.2675 | 1.9905 | 2.0817 | 1.8757 | -0.1148 |
| Causal transformer (M4) | 3.0122 | 3.3234 | 2.9638 | 3.4053 | +0.4416 |

## Held-out results

| Architecture | Variant | Test error (px) | Test | Checkpoint SHA-256 |
| --- | --- | ---: | --- | --- |
| Current clip MLP (M1) | joint | 1.8210 | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/xpl8qwd3) | `9172626307a20e0fd2000895d856fe9f794dceb6fd8d6c7adf9d401b229364ec` |
| Causal GRU (M2) | joint | 1.7374 | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/oawsscpg) | `7b34b8cb8ebcade3ff3c0f04707f710c43a4b336b30580fc9e2e95bf56c9e23e` |
| Future embedding GRU (M3) | joint | 1.8971 | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/gjh4h1by) | `1a1ad7deb2cf1eefee19d7e6bb03afbbc72e7122cd86069850ce0604be2b78cc` |
| Causal transformer (M4) | joint | 3.4108 | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/m6h3a9fq) | `1ec0de2d04a05be81e7b4f6771408d743f6be177cd7d6bcde0e41dd5b36395f2` |

## Reproduce

Use the [reviewed plan](s5-joint-capacity-plan.json), pinned revision
`58f75c8f88b2da94ec2c841d960b5028fdf7d647`, and locked CUDA training
environment on floodcity. Set a fresh output root in a copy of the plan and
recompute its SHA-256. Use the authorized W&B credentials for the Forge
project. Each worker holds the lease for its assigned physical A100.

```bash
training/run_size_ablation_worker.sh "$PLAN" "$PLAN_SHA" "$ARCH"
```

After all four workers exit successfully, verify the fit reports and bind their
validation-selected checkpoints. The prior selection is the verified 12-fit
record from [PR #22](https://github.com/sunildkumar/cv_final_project/pull/22).

```bash
uv run --project training --locked --offline --no-sync --extra cu128 python \
  -m cv_final_project.synthetic_capacity_report select-joint --plan "$PLAN" \
  --expected-plan-sha256 "$PLAN_SHA" --output-dir "$PRETEST_DIR" \
  --prior-selection "$PRIOR_SELECTION" --expected-prior-selection-sha256 "$PRIOR_SHA"
training/run_size_ablation_tests.sh "$PLAN" "$PLAN_SHA" "$SELECTION" "$SELECTION_SHA" "$TEST_ROOT"
uv run --project training --locked --offline --no-sync --extra cu128 python \
  -m cv_final_project.synthetic_capacity_report report --selection "$SELECTION" \
  --expected-selection-sha256 "$SELECTION_SHA" --fit-root "$FIT_ROOT" \
  --test-root "$TEST_ROOT" --source-manifest "$SOURCE_MANIFEST" --output "$REPORT"
```

Exact run artifacts are under `~/cv_final_project/outputs/s5-joint-capacity.BZRhWK`
on floodcity. The comparison uses one seed and the same synthetic test set
as the previous S5 studies.
