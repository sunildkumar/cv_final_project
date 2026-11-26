# S5 training-duration follow-up

The balanced 2× configurations were refit from the same seed. Training ran for up to 240 epochs, with earlier stopping after sustained train/validation divergence. Each fit's checkpoint minimizes validation mean Euclidean XY error.
Each fit used Adam at learning rate 0.001, up to 240 epochs, batch size 128, and seed 2026.

- Plan SHA-256 `326b2e88032013cb588b2ec1d212443908ea03d8264acfe471fded1d55d1e5c7`
- Source manifest SHA-256 `7fb34d4b53e60fabf6e64be90237b938040b964ce02c77656b835d54bf736ccb`
- Cache manifest SHA-256 `980c03baa3abd942da651b9f7f978dd6f1a25e05fae1a164470992939402dd01`

| Architecture | Variant | Width | Depth | Parameters | Validation error (px) | Selected | Fit |
| --- | --- | ---: | ---: | ---: | ---: | :---: | --- |
| Current clip MLP (M1) | long2x | 208 | 3 | 302,610 | 1.2828 | Yes | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/0hg7op6o) |
| Causal GRU (M2) | long2x | 344 | 3 | 2,838,690 | 1.3186 | Yes | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/s7qdxilb) |
| Future embedding GRU (M3) | long2x | 344 | 3 | 3,014,946 | 1.3175 | Yes | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/y9iwy8fp) |
| Causal transformer (M4) | long2x | 168 | 5 | 1,321,826 | 1.8867 | Yes | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/6yv1daio) |

## Validation comparison by training duration

Archived selection SHA-256 `4fb259d62a4045041340131410617d17d1b0a971826c2e6c4cf3b2455c05568f`

| Architecture | Epochs completed | Stop | Prefix coverage | Prefix best (px) | Full run best (px) | Full minus prefix (px) | Archived coverage | Archived best (px) | Full minus archived (px) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Current clip MLP (M1) | 240 | epoch_budget | 120/120 | 1.4761 (epoch 101) | 1.2828 (epoch 220) | -0.1932 | 120/120 | 1.4761 | -0.1932 |
| Causal GRU (M2) | 240 | epoch_budget | 120/120 | 1.5523 (epoch 110) | 1.3186 (epoch 229) | -0.2337 | 120/120 | 1.5523 | -0.2337 |
| Future embedding GRU (M3) | 240 | epoch_budget | 120/120 | 1.6391 (epoch 117) | 1.3175 (epoch 230) | -0.3215 | 120/120 | 1.6391 | -0.3215 |
| Causal transformer (M4) | 240 | epoch_budget | 120/120 | 2.3452 (epoch 114) | 1.8867 (epoch 236) | -0.4586 | 120/120 | 2.3452 | -0.4586 |

| Architecture | Compared epochs | Max absolute train difference (px) | Max absolute validation difference (px) |
| --- | ---: | ---: | ---: |
| Current clip MLP (M1) | 120 | 0 | 0 |
| Causal GRU (M2) | 120 | 0 | 0 |
| Future embedding GRU (M3) | 120 | 0 | 0 |
| Causal transformer (M4) | 120 | 0 | 0 |

## Held-out results

| Architecture | Variant | Test error (px) | Test | Checkpoint SHA-256 |
| --- | --- | ---: | --- | --- |
| Current clip MLP (M1) | long2x | 1.3118 | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/w6wge804) | `c9b3285edd9074159c3b69233259d93f0ce7ecd7cbb08ea0d1d76d938793c828` |
| Causal GRU (M2) | long2x | 1.3141 | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/82q2ivt9) | `5eb21c4b1bc0bb6fcd05df40f863a798af39b117ea312bf85498a68336f4c295` |
| Future embedding GRU (M3) | long2x | 1.3510 | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/efuet85d) | `aa1b97315da9067b1c5eed1df71d2941d2c95269547024d7678bca889a542a47` |
| Causal transformer (M4) | long2x | 1.8868 | [W&B](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/2lz7q2xf) | `8886c7ca0e3f1d3c226036f401389ff015db65979c586f69f8198b1a88d4df97` |

## Reproduce

Use the [frozen plan](s5-240-epoch-training-plan.json), commit `f62efd1d6fc0403ad2dc0bef9c8040bcb23260dd`,
and the locked CUDA training environment on floodcity. Create a fresh output
root, recompute the plan digest, load the authorized Forge W&B credential,
and launch one worker per assigned A100 as in
[the 120-epoch procedure](s5-extended-training.md#reproduce).

The selection command takes the archived **120-epoch** fit root and selection
rather than the 60-epoch archive. The exact paths and selection digest are in
the frozen 240-epoch plan. The test launcher takes the new frozen selection.

Artifacts are under `/millcreek/home/sunil/cv_final_project/outputs/s5-longer-240.rwe1C5` on floodcity. This comparison uses one
training seed and the same synthetic test split as the earlier S5 studies.
