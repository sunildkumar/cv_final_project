# Early forecasting of eventual Task 3 timeout

## Frozen protocol

At each of the first twelve 16-frame clip boundaries, predict whether the
rollout will reach the 520-step limit without simulator success. Timeout is
positive. Every episode remains active through frame 191. The earliest and
latest predictions use frames through 15 and 191 (0.75 and 9.55 s at 20 Hz).
This target measures eventual noncompletion within the policy budget.
A positive label can include recoverable situations.

Use the exact paired cache identities, scene assignments, nine architectures,
widths and training hyperparameters in the [completion report](task3-streaming-production.md).
Each forecast uses only the observed prefix. DINOv2 reads the latest frame.
V-JEPA 2 reads the latest clip. The recurrent variants additionally carry
state. Training uses AdamW at 0.001, weight decay 0.01, batch size 32 and
dropout 0.1. Two-layer widths are 384 for both MLPs, 288 for the RNN and
128 for the GRU and four-token memory Transformer. The four video models
each run with auxiliary weight zero and one. The image baseline uses zero.
The cache manifests remain frozen. All 700 training trajectories contribute
12 classification examples each. The 227 timeout episodes contribute 2,724
positive examples and 473 successful episodes contribute 5,676 negatives.
Weight positives by 473/227 in BCE, giving each class total nominal weight
5,676. Validation has 49 timeouts among 150 episodes. Test has 50 among 150.

Each model receives at most the first 12 embeddings. State resets at episode
boundaries. Residual variants add unit-weight embedding MSE from these same
12 prediction origins to available targets one, two and three clips ahead.
Later embeddings can serve as targets only. Availability differs by outcome
because recording stops at success. The table gives valid pairs in offset
order. Each row's maximum per offset equals 12 times its episode count.

| Split | Outcome | Episodes | +0.8 s | +1.6 s | +2.4 s |
|---|---|---:|---:|---:|---:|
| Train | Success | 473 | 5660 | 5481 | 5158 |
| Train | Timeout | 227 | 2724 | 2724 | 2724 |
| Validation | Success | 101 | 1208 | 1164 | 1095 |
| Validation | Timeout | 49 | 588 | 588 | 588 |
| Test | Success | 100 | 1195 | 1154 | 1080 |
| Test | Timeout | 50 | 600 | 600 | 600 |

Select the first checkpoint maximizing the arithmetic mean of validation AP
at frames 15, 63, 111, 159 and 191. Stop after 12 epochs without improvement
or 100 epochs. Choose the highest validation threshold maximizing balanced
accuracy separately at each cutoff. Freeze all selections before scoring
test. Report AP, AUROC, prevalence, count and balanced accuracy by cutoff.
The train-only elapsed-time lookup is constant within a cutoff, giving AP
equal to prevalence and AUROC and balanced accuracy of 0.5. Pooled metrics
remain available as diagnostics. This is one seed (2026) on one task.

## Reproduction

Use revision 0daf65037638752f553564dd17fa67cccfb4d492. Expose one assigned
GPU and export W&B credentials. Our fit workers used RTX 3090s on
bumbershoot1 and RTX 4090s on bumbershoot2. Raw metrics, predictions,
selection and cache hashes, checkpoints and CSV histories are on shared
storage under ~/cv-task3-timeout/outputs/timeout. The input collection is
documented in [PR 44](https://github.com/sunildkumar/cv_final_project/pull/44)
and the caches in [PR 45](https://github.com/sunildkumar/cv_final_project/pull/45).
Workers can shard with --only after the first worker writes plan.json.

```sh
uv sync --project training --locked --extra cu128
export OMP_NUM_THREADS=2
cache=~/cv-task3-cache/outputs/production
uv run --project training --locked --no-sync python scripts/task3_matrix.py fit --target timeout --cache "$cache" --output outputs/timeout
uv run --project training --locked --no-sync python scripts/task3_timeout_audit.py outputs/timeout "$cache/vjepa/manifest.jsonl" --freeze-selections
uv run --project training --locked --no-sync python scripts/task3_matrix.py test --target timeout --cache "$cache" --output outputs/timeout
uv run --project training --locked --no-sync python scripts/task3_timeout_audit.py outputs/timeout "$cache/vjepa/manifest.jsonl"
```

## Results

Each listed test cutoff contains the same 150 episodes across 30 held-out
scenes, with 50 positives (prevalence 0.3333). Each validation cutoff has
150 episodes across 30 separate scenes, with 49 positives (0.3267). Scores
are unitless fractions. Each mean gives the five cutoffs equal weight.
The trailing 0 or 1 denotes the residual loss coefficient. Model names
link to W&B fit histories and each adjacent link opens the held-out run.
Epoch numbering starts at one. The gradient updates use all 12 early
cutoffs. The selected epoch maximizes validation mean AP at the five
prespecified times.


| Model | Selected / total epochs | Validation mean AP | Test mean AP | Test mean AUROC | Test mean balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Clock | — | 0.3267 | 0.3333 | 0.5000 | 0.5000 |
| [dino-mlp-0](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/eh9g0fgm) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/9dkdptwj) | 48 / 60 | 0.6942 | 0.7008 | 0.7853 | 0.7340 |
| [vjepa-mlp-0](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/n7saz56z) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/75c68x7i) | 33 / 45 | 0.6891 | 0.7114 | 0.8022 | 0.7390 |
| [vjepa-mlp-1](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/fv35ax3v) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/0rukme5z) | 19 / 31 | 0.6861 | 0.6960 | 0.7804 | 0.7170 |
| [vjepa-rnn-0](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/4uricx9x) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/xd9pbosu) | 72 / 84 | 0.7205 | 0.7204 | 0.7977 | 0.7530 |
| [vjepa-rnn-1](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/jcgjst4n) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/fmq5wbio) | 19 / 31 | 0.6976 | 0.7063 | 0.7868 | 0.7290 |
| [vjepa-gru-0](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/3q1mpmnc) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/a9bwxzpu) | 50 / 62 | 0.7278 | 0.7202 | 0.8033 | 0.7580 |
| [vjepa-gru-1](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/qatmbec8) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/izsz2n0t) | 58 / 70 | 0.7215 | 0.7188 | 0.7986 | 0.7580 |
| [vjepa-transformer-0](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/yqxe0hf0) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/wxi0qynr) | 88 / 100 | 0.7137 | 0.7160 | 0.8024 | 0.7220 |
| [vjepa-transformer-1](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/2nq35wo0) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/62ycygn1) | 42 / 54 | 0.7068 | 0.7083 | 0.7964 | 0.7480 |

### AP

| Model | 0.75 s | 3.15 s | 5.55 s | 7.95 s | 9.55 s |
|---|---:|---:|---:|---:|---:|
| Clock | 0.3333 | 0.3333 | 0.3333 | 0.3333 | 0.3333 |
| dino-mlp-0 | 0.3396 | 0.4052 | 0.8273 | 0.9635 | 0.9684 |
| vjepa-mlp-0 | 0.3774 | 0.4105 | 0.8549 | 0.9480 | 0.9660 |
| vjepa-mlp-1 | 0.3556 | 0.3722 | 0.8430 | 0.9480 | 0.9612 |
| vjepa-rnn-0 | 0.3753 | 0.4021 | 0.8666 | 0.9735 | 0.9847 |
| vjepa-rnn-1 | 0.3793 | 0.3729 | 0.8396 | 0.9573 | 0.9823 |
| vjepa-gru-0 | 0.3652 | 0.4035 | 0.8769 | 0.9697 | 0.9855 |
| vjepa-gru-1 | 0.3682 | 0.3958 | 0.8756 | 0.9673 | 0.9871 |
| vjepa-transformer-0 | 0.3736 | 0.4294 | 0.8443 | 0.9613 | 0.9711 |
| vjepa-transformer-1 | 0.3753 | 0.3918 | 0.8379 | 0.9552 | 0.9813 |

### AUROC

| Model | 0.75 s | 3.15 s | 5.55 s | 7.95 s | 9.55 s |
|---|---:|---:|---:|---:|---:|
| Clock | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.5000 |
| dino-mlp-0 | 0.5354 | 0.5690 | 0.8606 | 0.9794 | 0.9820 |
| vjepa-mlp-0 | 0.5676 | 0.6226 | 0.8878 | 0.9594 | 0.9734 |
| vjepa-mlp-1 | 0.5350 | 0.5624 | 0.8716 | 0.9608 | 0.9722 |
| vjepa-rnn-0 | 0.5580 | 0.5754 | 0.8850 | 0.9798 | 0.9902 |
| vjepa-rnn-1 | 0.5634 | 0.5476 | 0.8644 | 0.9698 | 0.9888 |
| vjepa-gru-0 | 0.5568 | 0.6064 | 0.8878 | 0.9760 | 0.9896 |
| vjepa-gru-1 | 0.5736 | 0.5630 | 0.8902 | 0.9744 | 0.9918 |
| vjepa-transformer-0 | 0.5580 | 0.6332 | 0.8700 | 0.9706 | 0.9800 |
| vjepa-transformer-1 | 0.5672 | 0.6046 | 0.8562 | 0.9684 | 0.9854 |

### Balanced accuracy

| Model | 0.75 s | 3.15 s | 5.55 s | 7.95 s | 9.55 s |
|---|---:|---:|---:|---:|---:|
| Clock | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.5000 |
| dino-mlp-0 | 0.5500 | 0.5500 | 0.7500 | 0.9150 | 0.9050 |
| vjepa-mlp-0 | 0.5550 | 0.5450 | 0.7800 | 0.8800 | 0.9350 |
| vjepa-mlp-1 | 0.5000 | 0.5300 | 0.7800 | 0.8750 | 0.9000 |
| vjepa-rnn-0 | 0.5550 | 0.5100 | 0.8150 | 0.9450 | 0.9400 |
| vjepa-rnn-1 | 0.5550 | 0.5100 | 0.7700 | 0.8900 | 0.9200 |
| vjepa-gru-0 | 0.4950 | 0.5600 | 0.8400 | 0.9450 | 0.9500 |
| vjepa-gru-1 | 0.5500 | 0.5600 | 0.8000 | 0.9250 | 0.9550 |
| vjepa-transformer-0 | 0.5250 | 0.5700 | 0.6700 | 0.9100 | 0.9350 |
| vjepa-transformer-1 | 0.5400 | 0.5400 | 0.8000 | 0.9100 | 0.9500 |

### Validation-selected threshold

| Model | 0.75 s | 3.15 s | 5.55 s | 7.95 s | 9.55 s |
|---|---:|---:|---:|---:|---:|
| Clock | 0.3248 | 0.3248 | 0.3248 | 0.3248 | 0.3248 |
| dino-mlp-0 | 0.4738 | 0.3954 | 0.7346 | 0.5926 | 0.4994 |
| vjepa-mlp-0 | 0.4844 | 0.4367 | 0.3834 | 0.7158 | 0.5963 |
| vjepa-mlp-1 | 0.4940 | 0.4571 | 0.3993 | 0.6226 | 0.4162 |
| vjepa-rnn-0 | 0.4849 | 0.4964 | 0.5396 | 0.2535 | 0.4838 |
| vjepa-rnn-1 | 0.5978 | 0.5253 | 0.5808 | 0.6025 | 0.5423 |
| vjepa-gru-0 | 0.5276 | 0.4609 | 0.3777 | 0.2127 | 0.3077 |
| vjepa-gru-1 | 0.5117 | 0.4799 | 0.6069 | 0.7225 | 0.7063 |
| vjepa-transformer-0 | 0.5137 | 0.5567 | 0.3092 | 0.4905 | 0.2861 |
| vjepa-transformer-1 | 0.4972 | 0.5030 | 0.3059 | 0.4232 | 0.2903 |

### Test embedding error reduction relative to persistence

| Model | +0.8 s | +1.6 s | +2.4 s |
|---|---:|---:|---:|
| vjepa-mlp-1 | 57.1% | 66.9% | 67.8% |
| vjepa-rnn-1 | 60.8% | 67.9% | 66.7% |
| vjepa-gru-1 | 60.5% | 69.4% | 69.0% |
| vjepa-transformer-1 | 61.5% | 69.5% | 69.0% |


## Interpretation

The plain GRU led validation at 0.7278 mean AP and reached 0.7202 on test.
The strongest change across models occurred between the 3.15 s and 5.55 s
checkpoints. The selected GRU rose from 0.4035 to 0.8769 AP and the
single-frame DINO baseline rose from 0.4052 to 0.8273. The same episodes
remain active throughout, so changing prevalence and early termination cannot
account for this rise. Identifying the visual event responsible requires
examining trajectories. The aggregate metrics alone cannot establish a cause.

All three memory architectures slightly improved mean AP over the current
video clip among classification-only fits. The largest gain was 0.0091.
Every auxiliary head reduced embedding MSE relative to persistence, yet
all four paired mean AP changes were negative, from −0.0154 to −0.0014.
All scene-bootstrap intervals for memory versus the corresponding MLP
include zero. Among the four auxiliary comparisons, only the MLP interval
excludes zero (−0.0289 to −0.0024). These pointwise intervals cover scene
sampling under one training seed and have no multiplicity adjustment.
See the [paired scene analysis
and figures](https://github.com/sunildkumar/cv_final_project/pull/47) for
uncertainty and within-scene comparisons.

Targets near the end of successful recordings are less often observable,
particularly at +2.4 s. Auxiliary gradients therefore sample a slightly
different outcome mix at each offset. Weighted scores and thresholds should
be interpreted as operating points. They have no independent calibration.
The results apply to this task, policy, scene distribution and timeout budget.
