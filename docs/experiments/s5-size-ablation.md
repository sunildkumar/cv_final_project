# S5 width/depth ablation

For each architecture, the variant with the lowest validation mean Euclidean XY error was selected. Exact ties favor original, then wide, then deep.
Each fit used Adam at learning rate 0.001, 60 epochs, batch size 128, and seed 2026.

- Plan SHA-256 `60cb9d0d2a369b592b628f680b9311a9a4d2c525f9b647679309d28c9ba62a08`
- Source manifest SHA-256 `7fb34d4b53e60fabf6e64be90237b938040b964ce02c77656b835d54bf736ccb`
- Cache manifest SHA-256 `980c03baa3abd942da651b9f7f978dd6f1a25e05fae1a164470992939402dd01`

| Architecture | Variant | Width | Depth | Parameters | Validation error (px) | Selected | Fit |
| --- | --- | ---: | ---: | ---: | ---: | :---: | --- |
| Current clip MLP (M1) | original | 128 | 1 | 133,506 | 1.9322 | — | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/wqkby59w) |
| Current clip MLP (M1) | wide | 256 | 1 | 264,962 | 2.0272 | — | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/u6u2t1sh) |
| Current clip MLP (M1) | deep | 128 | 2 | 150,018 | 1.6767 | Yes | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/f0pvm9n1) |
| Causal GRU (M2) | original | 128 | 1 | 443,394 | 2.0113 | — | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/uctf9lro) |
| Causal GRU (M2) | wide | 256 | 1 | 985,090 | 1.9116 | — | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/8srkbcfc) |
| Causal GRU (M2) | deep | 128 | 2 | 542,466 | 1.8492 | Yes | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/a30nc61x) |
| Future embedding GRU (M3) | original | 128 | 1 | 592,002 | 2.2675 | — | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/bc0tspyw) |
| Future embedding GRU (M3) | wide | 256 | 1 | 1,150,082 | 1.9905 | Yes | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/ar8k43g7) |
| Future embedding GRU (M3) | deep | 128 | 2 | 691,074 | 2.0817 | — | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/damv3byl) |
| Causal transformer (M4) | original | 128 | 2 | 404,866 | 3.0122 | — | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/5vcoh3t2) |
| Causal transformer (M4) | wide | 256 | 2 | 1,334,018 | 3.3234 | — | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/0aopwlhd) |
| Causal transformer (M4) | deep | 128 | 4 | 669,826 | 2.9638 | Yes | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/s6z2jzas) |

## Held-out results

| Architecture | Variant | Test error (px) | Test | Checkpoint SHA-256 |
| --- | --- | ---: | --- | --- |
| Current clip MLP (M1) | deep | 1.6883 | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/rpox0pt1) | `98bcc8aee2c997e59629a1e4a712b24f4c23f0544cd88f8c2c70a4d416f4af30` |
| Causal GRU (M2) | deep | 1.8624 | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/gs1b650m) | `72884b5f95c6701164eacd76ce724e9f97e6f2db081305552ab73185ce8d2c38` |
| Future embedding GRU (M3) | wide | 2.0068 | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/m1sqerw2) | `7b84c0b1ab4f7522777b08af6ca6a5b56068fac28f2ad5a4240111318b8b26da` |
| Causal transformer (M4) | deep | 2.9680 | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/fm7ch8hs) | `dcfbcf01a8b99dc0fe88a7d99c3b798f7201d0c385ba5184e2dc62b669593a68` |

## Reproduce

Use the [reviewed plan](s5-size-ablation-plan.json) and the pinned training
checkout on floodcity. Update the output root in a copy of the plan, compute
its SHA-256, and use a prepared CUDA training environment with project W&B
credentials. Launch one worker per architecture using its assigned GPU.

```bash
training/run_size_ablation_worker.sh "$PLAN" "$PLAN_SHA" "$ARCH"
```

Once all 12 fits pass, freeze the selection before opening test payloads.

```bash
uv run --project training --locked --offline --no-sync --extra cu128 python \
  -m cv_final_project.synthetic_capacity_report select --plan "$PLAN" \
  --expected-plan-sha256 "$PLAN_SHA" --output-dir "$PRETEST_DIR"
training/run_size_ablation_tests.sh "$PLAN" "$PLAN_SHA" "$SELECTION" "$SELECTION_SHA" "$TEST_ROOT"
uv run --project training --locked --offline --no-sync --extra cu128 python \
  -m cv_final_project.synthetic_capacity_report report --selection "$SELECTION" \
  --expected-selection-sha256 "$SELECTION_SHA" --fit-root "$FIT_ROOT" \
  --test-root "$TEST_ROOT" --source-manifest "$SOURCE_MANIFEST" --output "$REPORT"
```

This is a single-seed comparison on the synthetic split from the original S5
pilot. The table tests for a size effect on validation at a fixed 2,400 updates.
The original-size 60-epoch reruns are the matched controls. The held-out split
was also used in the earlier S5 pilot.

- Full campaign artifacts: `/millcreek/home/sunil/cv_final_project/outputs/s5-size-ablation.ilFlVf` on floodcity.
