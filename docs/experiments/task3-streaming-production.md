# Forecasting drawer-task completion with streaming memory

## Question and protocol

Does carrying state improve anticipation of completion? Does predicting future
embeddings help at the same label budget? We used every eligible training
window from LIBERO Task 3. The event is first simulator success in the next
three seconds. The camera stream is sampled at 20 Hz. Each model updates at
the end of a non-overlapping 16-frame clip. The final incomplete clip has no
input embedding. A success in that tail still counts as a target. We exclude
cutoffs at or after success and mask incomplete negative horizons.

The [collection](https://github.com/sunildkumar/cv_final_project/pull/44)
used 200 independently sampled scenes, each with five attempts. Each scene had one clean attempt and two
replicates at each Gaussian action noise standard deviation (0.02 and 0.05).
The collector perturbed translation and rotation before clipping. Attempts also vary in policy
seed. All outcomes and noise settings are pooled. The ten pilot scenes are
disjoint. These counts come from the production audit and scoring exports.

| Split | Scene IDs | Rollouts | Eligible windows | Positive windows |
|---|---|---:|---:|---:|
| Train | 0–139 | 700 | 13,368 | 1,776 |
| Validation | 140–169 | 150 | 2,851 | 378 |
| Test | 170–199 | 150 | 2,838 | 367 |

The [frozen protocol](../task3-training.md) specifies all nine variants. Every
fit used seed 2026, AdamW at 0.001 with default weight decay 0.01, dropout
0.1, batch size 32 full trajectories and weighted BCE with positive weight
11592/1776. State starts fresh for each rollout. Optional residual supervision
adds unit-weight mean squared error against available future clip embeddings
at offsets one, two and three. Classification labels and future embeddings
have independent availability masks. For each cutoff, later clips serve only as targets for that prediction.
The image MLP receives the last frame through DINOv2. The video variants
receive V-JEPA 2 pooled clip embeddings. Both encoders stay frozen. The
elapsed-time baseline estimates the smoothed training event rate at each
clip index. The persistence baseline copies the current embedding.

We selected each first maximum validation window AP checkpoint, stopping at
100 epochs or after 12 epochs without improvement. Validation selected the
highest score threshold maximizing balanced accuracy for each classifier and
the clock baseline. All nine selection files were hashed before test evaluation.
AP is the primary threshold-independent metric. Brier scores describe raw
weighted-loss outputs, whose calibration can differ from event probabilities.

## Reproduction

The [paired caches](https://github.com/sunildkumar/cv_final_project/pull/45)
are on shared storage at ~/cv-task3-cache/outputs/production. The collection
plan digest is 9458f09a9c250b5669d1d0c0768a32df648edc6da3db7be04b333910edd36edd.
The frozen plan records these SHA-256 manifest identities and encoder revisions.

| Encoder | Revision | Manifest SHA-256 |
|---|---|---|
| V-JEPA 2 | b3c1679b7c34d3255ef3547f27c7b226aefab26f | d9170cb15fdead1874f2623e9bbecd325ad2169e1fd7b3a1e850e23ef3c6fdbf |
| DINOv2 | 47b73eefe95e8d44ec3623f8890bd894b6ea2d6c | 9f5bb7d33267524faa9904419640e06bbfb94d42e5eedcfb7953683d0efa9eb4 |

From a clean checkout of ee68d8df89955d2812e7e0fa172703e72bd737be,
expose one allocated GPU and export the W&B credential. We sharded the same
commands with --only across bumbershoot1 RTX 3090s and bumbershoot2 RTX
4090s. Checkpoint restoration and held-out evaluation used CPU. On shared
storage ~/cv-task3-train/outputs/production contains plan.json, frozen
selection hashes, per-fit configurations, weights, validation histories,
per-window predictions, precision-recall points and test metrics. Set
REPORT_ROOT to the absolute path of a second checkout containing this report.
The freeze command reproduces the original pre-test hash and validation checks.

```sh
uv sync --project training --locked --extra cu128
export OMP_NUM_THREADS=2
uv run --project training --locked --no-sync python scripts/task3_matrix.py fit \
  --cache ~/cv-task3-cache/outputs/production --output outputs/production
uv run --project training --locked --no-sync python "$REPORT_ROOT/scripts/task3_analysis.py" \
  outputs/production ~/cv-task3-cache/outputs/production/vjepa/manifest.jsonl --freeze-selections
uv run --project training --locked --no-sync python scripts/task3_matrix.py test \
  --cache ~/cv-task3-cache/outputs/production --output outputs/production
```

Use the analysis script from this report revision on the completed output.
It reconstructs eligible windows from frame indices, checks selected thresholds
and scoring exports, then resamples whole test scenes 2,000 times with seed
2026. Each paired AP difference uses the same draw for both models and retains
all attempts and windows in sampled scenes. Intervals are pointwise percentile
intervals conditional on these fitted models. They exclude training-seed
variation and have no multiplicity adjustment.

```sh
uv run --project training --locked --extra cpu python scripts/task3_analysis.py \
  ~/cv-task3-train/outputs/production ~/cv-task3-cache/outputs/production/vjepa/manifest.jsonl
```

## Results

All scores are unitless fractions. Metrics after validation AP use the test split.
Model suffix 0 denotes classification alone
and 1 adds the residual loss. Each model name links to its W&B fit.

| Model | Validation AP | Test AP | Balanced accuracy | Precision | Recall | Brier | Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clock | 0.5072 | 0.5271 | 0.8605 | 0.3703 | 0.9646 | 0.0720 | 0.0652 |
| [dino-mlp-0](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/9982dcdu) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/7b3v4qmu) | 0.8698 | 0.8844 | 0.9263 | 0.5895 | 0.9510 | 0.0540 | 0.3950 |
| [vjepa-mlp-0](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/ofsprst5) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/u01jbznx) | 0.9001 | 0.9227 | 0.9489 | 0.7172 | 0.9537 | 0.0422 | 0.5492 |
| [vjepa-mlp-1](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/jdxfxdub) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/fuiogjb0) | 0.8950 | 0.9255 | 0.9489 | 0.6821 | 0.9646 | 0.0372 | 0.3809 |
| [vjepa-rnn-0](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/j7m2gcnf) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/0v8ou8i1) | 0.9052 | 0.9280 | 0.9520 | 0.7117 | 0.9619 | 0.0352 | 0.4325 |
| [vjepa-rnn-1](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/y7th3c5y) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/pn8arobl) | 0.9079 | 0.9302 | 0.9540 | 0.7263 | 0.9619 | 0.0412 | 0.5482 |
| [vjepa-gru-0](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/b9gmskuj) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/h5mu1vj2) | 0.9163 | 0.9305 | 0.9593 | 0.7674 | 0.9619 | 0.0442 | 0.6767 |
| [vjepa-gru-1](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/yh2piqsa) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/opm7v26t) | 0.9229 | 0.9133 | 0.9420 | 0.6623 | 0.9564 | 0.0504 | 0.5523 |
| [vjepa-transformer-0](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/r287m8xk) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/edcqbq4v) | 0.9046 | 0.9335 | 0.9497 | 0.7231 | 0.9537 | 0.0383 | 0.5015 |
| [vjepa-transformer-1](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/whgz6xoj) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/vcogo9gv) | 0.9081 | 0.9362 | 0.9530 | 0.7587 | 0.9510 | 0.0403 | 0.5909 |

## Paired test AP differences

| Model | Reference | Difference | 95% interval |
|---|---|---:|---:|
| vjepa-mlp-0 | dino-mlp-0 | +0.0383 | [+0.0088, +0.0684] |
| vjepa-mlp-0 | clock | +0.3955 | [+0.3168, +0.4746] |
| vjepa-mlp-1 | vjepa-mlp-0 | +0.0028 | [-0.0064, +0.0109] |
| vjepa-rnn-1 | vjepa-rnn-0 | +0.0022 | [-0.0064, +0.0101] |
| vjepa-rnn-0 | vjepa-mlp-0 | +0.0053 | [-0.0146, +0.0235] |
| vjepa-rnn-1 | vjepa-mlp-1 | +0.0047 | [-0.0119, +0.0210] |
| vjepa-gru-1 | vjepa-gru-0 | -0.0171 | [-0.0285, -0.0073] |
| vjepa-gru-0 | vjepa-mlp-0 | +0.0078 | [-0.0277, +0.0333] |
| vjepa-gru-1 | vjepa-mlp-1 | -0.0122 | [-0.0475, +0.0158] |
| vjepa-transformer-1 | vjepa-transformer-0 | +0.0027 | [-0.0079, +0.0146] |
| vjepa-transformer-0 | vjepa-mlp-0 | +0.0108 | [-0.0059, +0.0273] |
| vjepa-transformer-1 | vjepa-mlp-1 | +0.0107 | [-0.0049, +0.0295] |

## Training diagnostics

| Model | Trainable parameters | Selected / total epochs | Last train AP | Last validation AP |
|---|---:|---:|---:|---:|
| dino-mlp-0 | 541,825 | 35 / 47 | 0.9304 | 0.8647 |
| vjepa-mlp-0 | 541,825 | 58 / 70 | 0.9077 | 0.8956 |
| vjepa-mlp-1 | 1,872,385 | 38 / 50 | 0.9019 | 0.8856 |
| vjepa-rnn-0 | 545,185 | 29 / 41 | 0.8732 | 0.8949 |
| vjepa-rnn-1 | 1,516,225 | 28 / 40 | 0.8922 | 0.8905 |
| vjepa-gru-0 | 542,337 | 45 / 57 | 0.9287 | 0.9006 |
| vjepa-gru-1 | 955,137 | 67 / 79 | 0.9488 | 0.9063 |
| vjepa-transformer-0 | 528,385 | 74 / 86 | 0.9158 | 0.8940 |
| vjepa-transformer-1 | 941,185 | 50 / 62 | 0.9068 | 0.9059 |

## Test embedding forecasts

| Model | Horizon (s) | Pairs | MSE | Persistence MSE | Skill | Cosine | Persistence cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| vjepa-mlp-1 | 0.8 | 2898 | 0.02799 | 0.06747 | 0.58521 | 0.99474 | 0.98731 |
| vjepa-mlp-1 | 1.6 | 2748 | 0.04232 | 0.12571 | 0.66335 | 0.99205 | 0.97645 |
| vjepa-mlp-1 | 2.4 | 2598 | 0.05384 | 0.15921 | 0.66181 | 0.98987 | 0.97027 |
| vjepa-rnn-1 | 0.8 | 2898 | 0.03098 | 0.06747 | 0.54082 | 0.99418 | 0.98731 |
| vjepa-rnn-1 | 1.6 | 2748 | 0.04783 | 0.12571 | 0.61949 | 0.99100 | 0.97645 |
| vjepa-rnn-1 | 2.4 | 2598 | 0.06014 | 0.15921 | 0.62225 | 0.98869 | 0.97027 |
| vjepa-gru-1 | 0.8 | 2898 | 0.03218 | 0.06747 | 0.52304 | 0.99395 | 0.98731 |
| vjepa-gru-1 | 1.6 | 2748 | 0.04843 | 0.12571 | 0.61472 | 0.99089 | 0.97645 |
| vjepa-gru-1 | 2.4 | 2598 | 0.05932 | 0.15921 | 0.62740 | 0.98884 | 0.97027 |
| vjepa-transformer-1 | 0.8 | 2898 | 0.03264 | 0.06747 | 0.51624 | 0.99387 | 0.98731 |
| vjepa-transformer-1 | 1.6 | 2748 | 0.05006 | 0.12571 | 0.60175 | 0.99058 | 0.97645 |
| vjepa-transformer-1 | 2.4 | 2598 | 0.06204 | 0.15921 | 0.61032 | 0.98833 | 0.97027 |

## Interpretation and limitations

The elapsed-time baseline reaches 0.8605 balanced accuracy despite precision
of only 0.3703. Completion timing alone carries substantial information. The
single-image DINO model reaches 0.8844 AP. Switching to one V-JEPA clip adds
0.0383 AP. That comparison changes both encoder pretraining and visual input,
so motion alone cannot explain the difference without another control.

Every paired interval comparing longer memory to the corresponding video MLP
includes zero. The current clip may already expose much of the task progress.
Memory can also encode elapsed time. Testing scenarios with broader timing
variation and independently measured occlusion would help distinguish these
possibilities.

All residual heads reduce future MSE by 51.6–66.3% relative to persistence,
yet the corresponding classification gains for MLP, RNN and Transformer
are at most 0.0028 AP and their intervals include zero. The GRU loses 0.0171
AP with auxiliary supervision. The strongest embedding predictor by MSE at
every horizon is the MLP. Predictability of pooled future embeddings alone
therefore provides limited guidance for choosing an event classifier here.
Future metrics include only pairs that exist before recording ends. Longer
offsets systematically omit more near-terminal examples.

The residual GRU leads on validation (0.9229) and achieves 0.9133 on test.
The residual Transformer has the largest observed test AP (0.9362). Treat
that ranking as descriptive. All models reached the patience limit. Late
training AP exceeds late validation AP particularly for DINO and the residual
GRU, consistent with some overfitting. Training AP accumulates predictions
during parameter updates with dropout enabled. Validation uses fixed weights.

These results cover a single simulated task, policy family, camera, label
definition and seed. They measure near-term completion on unseen initial
states. The model receives no explicit failure timestamp. The designated
timeout and missing future windows limit inference about irreversible failures.
