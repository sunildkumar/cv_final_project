# Grouped LIBERO baseline held-out results

The experiment tested whether auxiliary future embedding prediction improves
success forecasting three seconds ahead when event labels are limited.
The fixed test split measures new rollouts of familiar tasks.

## Method and controls

The run used commit `c07cda8fcf7f52caecb3f1bc74b4cb000eee7d84` (PR #39),
LIBERO release revision `f631bbda6c1bb940ee6b9a8572b84187d87a8f64`,
and the frozen grouped protocol. The primary encoder was frozen V-JEPA 2
ViT-L 64f. Groups are initial states within tasks; task 4 was excluded. The
model sees two past clip embeddings. Windows without a known three-second
event target were censored. The held-out support was 2,708 supervised windows
(201 positive), plus 350 censored windows, from 139 rollouts and 67 groups
across nine familiar tasks.

The [production single-video gate](libero-production-gate-cache.md) passed before full training. The four models ran
at each of three nested label budgets, using seed 2026 and batch size 128.
The budgets retain whole training groups across tasks. The event model uses
unweighted BCE. The auxiliary GRU also minimizes valid future-embedding MSE
with weight 0.1, including future targets from training groups whose event
labels are hidden. All fits use dropout zero, Adam at 0.001, at most 240
epochs, and patience of 20 epochs.
Maximum validation macro-task AP selected each checkpoint, with lower macro
BCE for ties. Within each budget, the plain and auxiliary GRUs used the same
3090. The MLP and transformer baselines ran on a 4090. The authorized
held-out run evaluated the 12 validation-selected baseline checkpoints on
Bumbershoot 2 GPU 1. The [capacity comparisons](libero-capacity-validation.md)
used validation for checkpoint selection and comparison.

## Held-out test results

Metrics are task-macro averages. AP and Brier score are unitless, and BCE
is in nats. Every row scores the same ordered 2,708 supervised windows.
The train-only reference is a constant event probability per task and budget,
estimated from that budget's labeled training windows.

| Label budget | Labeled train windows | Model | AP | BCE | Brier | W&B |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| 10% | 1,368 | MLP | 0.513393 | 0.323142 | 0.067200 | [test run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/srdsuwxp) |
| 10% | 1,368 | Causal GRU | 0.477133 | 0.322711 | 0.084118 | [test run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/s8tau2t5) |
| 10% | 1,368 | Future-embedding GRU | 0.485550 | 0.354259 | 0.097986 | [test run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/cjpnu2vn) |
| 10% | 1,368 | Causal transformer | 0.393437 | 0.270433 | 0.074829 | [test run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/jfn70con) |
| 25% | 3,096 | MLP | 0.582904 | 0.213452 | 0.054711 | [test run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/4f66urne) |
| 25% | 3,096 | Causal GRU | 0.559359 | 0.162415 | 0.048400 | [test run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/5ltq7hly) |
| 25% | 3,096 | Future-embedding GRU | 0.578008 | 0.194440 | 0.060519 | [test run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/255ucr58) |
| 25% | 3,096 | Causal transformer | 0.539543 | 0.174800 | 0.054076 | [test run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/io26g7c6) |
| 100% | 12,548 | MLP | 0.645671 | 0.159444 | 0.042051 | [test run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/l7j6xd4r) |
| 100% | 12,548 | Causal GRU | 0.656448 | 0.170047 | 0.043786 | [test run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/srsmm0qf) |
| 100% | 12,548 | Future-embedding GRU | 0.662334 | 0.159895 | 0.044118 | [test run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/5zudkkbn) |
| 100% | 12,548 | Causal transformer | 0.616725 | 0.146254 | 0.044690 | [test run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/yes5b2in) |
| 10% | 1,368 | Train-only task prior | 0.084770 | 0.282811 | 0.077385 | — |
| 25% | 3,096 | Train-only task prior | 0.084770 | 0.273837 | 0.074919 | — |
| 100% | 12,548 | Train-only task prior | 0.084770 | 0.272421 | 0.074690 | — |

The auxiliary GRU has higher point-estimate ranking AP than the plain GRU
at every tested label budget. Its Brier score is higher at all three budgets.
A paired percentile bootstrap used 2,000 PCG64 draws with seed 20261202. Each
draw sampled whole initial-state groups with replacement within each task
and label-support stratum (mixed or negative-only) and kept their windows
together. The multiplicities were shared across both predictors and budgets.

| Label budget | Auxiliary GRU minus plain GRU AP | 95% percentile interval |
| --- | ---: | ---: |
| 10% | +0.008417 | [-0.036153, +0.061581] |
| 25% | +0.018649 | [-0.016876, +0.047535] |
| 100% | +0.005886 | [-0.026527, +0.034682] |

All three intervals include zero. The intervals condition on the single
held-out split, training seed, and validation-selected checkpoints. They
exclude retraining variation and preserve task and label-support structure.

## Validation checkpoint audit

All 12 fits stopped for patience. Train BCE pools labeled windows. Validation
BCE and AP weight tasks equally, so trends are interpreted within each series.
For all four full-label fits, final train BCE improved while validation BCE
worsened. AP decreased clearly for the MLP and two GRUs and stayed close to
the selected value for the transformer. This supports retaining early
stopping on this experiment.

| Budget | Model | Selected / last epoch | Selected train BCE | Selected val BCE | Selected val AP | Last train BCE | Last val BCE | Last val AP | W&B |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 10% | MLP | 16 / 36 | 0.055491 | 0.361460 | 0.625818 | 0.074181 | 0.265075 | 0.613850 | [fit curve](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/u4n9bu4f) |
| 25% | MLP | 16 / 36 | 0.078278 | 0.213977 | 0.662015 | 0.044740 | 0.366029 | 0.631141 | [fit curve](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/lf76gr5c) |
| 100% | MLP | 16 / 36 | 0.070039 | 0.159113 | 0.750959 | 0.043644 | 0.308354 | 0.706376 | [fit curve](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/crj6zqso) |
| 10% | Causal GRU | 30 / 50 | 0.071702 | 0.291478 | 0.597824 | 0.072044 | 0.270234 | 0.575122 | [fit curve](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/7fgvonln) |
| 25% | Causal GRU | 21 / 41 | 0.084960 | 0.160749 | 0.657275 | 0.098582 | 0.185222 | 0.657179 | [fit curve](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/nwy2l6os) |
| 100% | Causal GRU | 26 / 46 | 0.067603 | 0.164136 | 0.739744 | 0.051875 | 0.207226 | 0.695748 | [fit curve](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/3f2071jy) |
| 10% | Future-embedding GRU | 40 / 60 | 0.086231 | 0.293344 | 0.600892 | 0.047247 | 0.296901 | 0.569145 | [fit curve](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/ybi2adoz) |
| 25% | Future-embedding GRU | 25 / 45 | 0.085716 | 0.194609 | 0.660822 | 0.071901 | 0.227130 | 0.642514 | [fit curve](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/4fpxzj5v) |
| 100% | Future-embedding GRU | 11 / 31 | 0.086612 | 0.160489 | 0.726447 | 0.061156 | 0.186529 | 0.708746 | [fit curve](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/ewpssbsk) |
| 10% | Causal transformer | 3 / 23 | 0.235558 | 0.262935 | 0.544373 | 0.122702 | 0.225546 | 0.508331 | [fit curve](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/7ycs7ebr) |
| 25% | Causal transformer | 16 / 36 | 0.106663 | 0.159569 | 0.658492 | 0.061891 | 0.209587 | 0.587769 | [fit curve](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/6psjayqk) |
| 100% | Causal transformer | 17 / 37 | 0.082743 | 0.124468 | 0.770545 | 0.065871 | 0.149263 | 0.769522 | [fit curve](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/djl31e91) |

## Reproduction and receipts

The shared run is `/millcreek/home/sunil/cv_final_project/outputs/libero-parallel-gate.d8InZS`. The official scoring command ran through
`fit-dispatch/test-queue.sh bumbershoot2 1 GPU-78f61f97-3526-216d-f682-95adf299afe8`.
The queue checked the live GPU lease and ran the exact project checkout with
the verified training Python. The scoring process exited zero. The read-only release receipt records the
same GPU UUID and machine boot, an absent prior process, and an available
GPU lease at 03:59:45 UTC on December 2, 2026. To reproduce training and
scoring at this revision, use the [distributed runner commands](../libero-grouped-forecasting.md#parallel-execution-across-hosts)
with the pinned lock, seed, and bundle identities below.

Use the existing locked Python with CUDA hidden to run the two read-only
audits. The test audit re-derived macro AP, BCE and Brier scores from raw
predictions, verified the full ordered window membership, and recomputed
the train-only priors. The first audit invocation used system Python 3.10
and was corrected to the verified 3.12 runtime without re-running scoring.

```bash
run=/millcreek/home/sunil/cv_final_project/outputs/libero-parallel-gate.d8InZS
python="$HOME/.local/share/cv_final_project/s5-longer-240-cu128/bin/python"
CUDA_VISIBLE_DEVICES="" "$python" "$run/fit-dispatch/curve-audit.py" "$run/fits" --require-complete
CUDA_VISIBLE_DEVICES="" "$python" "$run/fit-dispatch/test-audit.py" "$run"
CUDA_VISIBLE_DEVICES="" "$python" "$run/fit-dispatch/paired-cluster-bootstrap.py" "$run" --seed 20261202 --replicates 2000
```

| Artifact relative to run | SHA-256 |
| --- | --- |
| `fit-bound/bundle.json` | `1b4a75a0b3125418571f1bdb115f8542a10c8b1cbd848ad3a0fca954c93226b9` |
| `full-bound/bundle.json` | `f3b8cf88f832d75fbea0fd56d247f10886a17bfeaf36b3b91aa79698701758a8` |
| `fits/selection.json` | `25bffe62e87b2de9dcb3da012c5e5cca4fd85d195e0551408e73e0200dc59e52` |
| `fit-dispatch/validation-seal.4fgPJP/validation-curves.json` | `b893c4b391bc83c6b63834d553f270c54e76941b2f9ef7b4c68dc25739f92209` |
| `test/comparison.json` | `c3e3aee506ca159534f11b72603d0a8656317d8766da7370f66ab9701e31acf0` |
| `fit-dispatch/test/attempt.EGCd4v/test-audit.json` | `9ed648030745004d6e6731892303da391398f5d3c1ea47453a005807d7339c23` |
| `fit-dispatch/test/attempt.EGCd4v/paired-bootstrap.json` | `cf750c89df22c4ade92531876678c143ea71c80d411986f3e455fe41a34ecbe2` |
| `fit-dispatch/releases/bumbershoot2-gpu1-test` | `5cff221c2c21887818c80117274cf688d1f6b185f161bd036ed986a4a03eaeaa` |
