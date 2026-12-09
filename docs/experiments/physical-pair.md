# Does predicting future visual tokens help forecast physical state?

## Protocol before qualification

Use the original moderate Task 3 scenes 0–139 for training and 140–169 for
validation. Include unresolved episodes. Read only train/validation token
payloads and simulator states. Do not run test. The input is a single frozen
16-frame V-JEPA 2 clip with 2,048 tokens of width 1,024. At cutoffs 15, 31,
47, … keep a window exactly when frame t+64 exists, including terminal
targets. Both arms see identical windows. This yields 16,090 windows across
700 training episodes and 3,471 across 150 validation episodes.

The only supervised state input to the loss is the future bowl XYZ,
gripper XYZ and signed drawer joint coordinate. Convert metres to cm.
Standardize each coordinate using its training-window population mean and
standard deviation. Predict absolute standardized state using seven linear
CLS outputs on the [same two-block raw head](raw-token-forecast.md).
Average squared error within each of three groups, then average groups and
windows equally. The auxiliary arm also predicts the token array exactly
four clips ahead via the shared tokenwise residual linear map. Add unscaled
mean token MSE with coefficient one. No future features or simulator state
enter either forward prediction.

Use the existing Lightning loop, fixed seed 2026, common shared weights,
order and CUDA RNG traces. AdamW at 1e-4, weight decay .01, 5% warmup,
gradient clip 1, dropout .1, no augmentation, bf16 on GPU. Microbatch 8,
accumulate 8 for effective batch 64. Evaluate train and validation in eval
mode every epoch. Record the auxiliary/main gradient norm ratio and cosine
on a fixed training microbatch at the first shared block. Use the first
minimum validation mean cm, up to 40 epochs with patience 8. Never tune on
test. One seed is exploratory.

Report mean per-window Euclidean cm for each XYZ group and mean absolute
cm for the drawer, then their equal mean. Separately for each group report
windows moving at least 2 cm between cutoff and target and the complement.
This retrospective stratification uses simulator truth. Copying true current
state is a privileged comparator. Compare with the separate frozen ridge
probes on matching windows. Auxiliary skill is one minus mean token MSE
divided by copying the current tokens' mean error against future tokens.

Qualification uses only 64 seeded training windows, 30 epochs (30 updates)
and training-error selection. It keeps the full training-only standardization
and reads no validation examples for fitting or model evaluation. Qualification
does not support generalization claims. Full fits await review of probe evidence.

## Commands

Use the locked GPU environment in training, an allocated device and project
W&B credentials. On Bumbershoot use `~/cv-task3-physical`. The token manifest
SHA256 is 6bf2ad09790f1d85409c7b5e8eb62c1fffd976e1ba46c2633ea6ecb074bac991.
Staging at 81b66ed checks each receipt, video identity and state archive hash.
State JSONL SHA256 is 536a7e0420fdea8062e3ab7504a7e8885ff417cf9ea4cb9c4b40e5be3f0ee1b4.

```bash
export PYTHONPATH=src
py=training/.venv/bin/python
manifest=~/cv-task3-tokens/outputs/production/manifest.jsonl
"$py" -m cv_final_project.physical_data --manifest "$manifest" \
  --root ~/cv-task3-moderate/outputs/production --output outputs/states.jsonl
for arm in direct aux; do
  "$py" -m cv_final_project.physical_train --manifest "$manifest" --states outputs/states.jsonl \
    --arm "$arm" --tiny --workers 0 --device gpu --wandb online --output "outputs/tiny/$arm"
done
```

## Verified targets and comparator

The independent data extraction matched all 19,561 current and future
vectors exactly. The privileged copy-current-state baseline on validation
has bowl/gripper/drawer errors 3.763/9.337/1.959 cm (mean 5.020 cm).
Moving counts are 982/2,404/643 of 3,471 windows. These groups overlap.

Run `"$py" -m cv_final_project.physical_audit outputs/tiny outputs/tiny-audit.json`
to check selected hashes, support, metrics, matching initialization, order
and CUDA RNG throughout overlapping epochs. For a full comparison use
the production pair directory instead. Before large fits, specify a paired
percentile interval on auxiliary minus direct cm error. Resample the 30
validation scenes with replacement, retaining all their windows. Use
2,000 shared draws with seed 2026. Report the equal-group mean, each object
and movement strata. Omit draws lacking a stratum and report valid counts.
This interval conditions on the selected models and ignores retraining and
selection uncertainty.

### Full comparison after qualification

The parent authorized the original pair after the training-only gate. Use
f59611d, the preceding commands with `--tiny` removed, `--workers 2` and
`outputs/production/$arm`. Keep one probe slot available and retain the
failure study queues. The locked trainer shares the original optimizer and
checkpoint logic. Only the state target and selection metric change.
The direct model has 25,202,695 trainable parameters. The auxiliary map
adds 1,049,600 parameters.

Compare with the [ridge probes](https://github.com/sunildkumar/cv_final_project/pull/68).
The primary cheap comparator uses pooled features. A spatial grid is
secondary. Verify exact episode, scene and source/target frame support and
compare current/future state values before scoring. Report paired cm
differences against both using the same shared resamples.

```bash
"$py" -m cv_final_project.physical_audit outputs/production outputs/physical-audit.json \
  --ridge ~/cv-state-probes/outputs/one/predictions.csv
uv run --no-project --with matplotlib==3.10.7 python scripts/plot_physical_pair.py \
  outputs/production outputs/figures --audit outputs/physical-audit.json
```

### Qualification results

At dccf4dd on RTX 4090, the 64 training-only windows yielded the following
best errors after 27 of 30 optimizer updates in both arms. The matching
initialization, minibatch order, CUDA RNG, prediction support, errors and
selection hashes passed the f59611d audit. No validation score informed
this check. Error fell from about 19.5 cm after the first update. These
numbers show optimization and substantial residual error on the small
training set. They cannot establish a generalization gain.

| W&B | Bowl cm | Gripper cm | Drawer cm | Mean cm |
|---|---:|---:|---:|---:|
| [Direct](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/38ijqxc3) | 5.216 | 4.841 | 1.636 | 3.897 |
| [Auxiliary](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/hxaozamn) | 5.227 | 4.847 | 1.628 | 3.901 |

Copying true current state averaged 4.770 cm on these windows. The
selected auxiliary arm reduced token MSE by 1.8% versus copying. Its fixed
probe auxiliary/main gradient norm ratio was .014. Artifacts are under
`~/cv-task3-physical/outputs/tiny` on Bumbershoot.
