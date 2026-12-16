# How much does the supervised monitor depend on clip history?

## Protocol frozen before GPU work

PAPER-05a tests the sensitivity of a supervised outcome classifier to clip
history. Use the matched 2 s development cohort from the [Transformer replication](bottle-matched-transformers.md).
It has 33,043 training windows from 700 scenes and 1,429 validation windows
from 30 disjoint scenes. The cohort uses the previous split and outcome
labels. The held-out split remains sealed.

Extract the latest observed frame of each current clip, at the inclusive
endpoint, and repeat it 16 times. Apply the [original cache protocol](bottle-continuous-cache.md),
including the V-JEPA 2 checkpoint revision
`b3c1679b7c34d3255ef3547f27c7b226aefab26f`, the original processor, SDPA,
BF16 autocast, batches padded to four and FP16 stored-token rounding before
FP32 4×4 and global pooling. Retain only pooled features in matched-row order.
The raw plan, pooled index and label NPZ SHA-256 digests are pinned in
`bottle_paper_cache.py`. Split episodes across two workers by their index in
the list of episodes with any matched windows, alternating between workers.
For each board, qualify four endpoints of one training episode and four of
one validation episode. Require bitwise agreement between isolated endpoint
frames and contiguous-clip endpoints, replayed contiguous pooled inputs and
the released pooled cache, and two constructions of repeated frame pooled
inputs. Require finite outputs, visible perturbation relative to the
contiguous input, and peak allocation below 22 GiB before expansion.

Use the archived global MLP and matched direct spatial Transformer recipes.
Train each architecture afresh on both visual conditions for seeds 2026–2028.
Use the same training-only inverse-frequency weights, seeds, input order,
AdamW (0.0003, weight decay 0.01), batch size 256, dropout 0.1, 20 epochs and
earliest highest validation macro-F1. Compute normalization separately for
each representation and visual condition using only the training rows.
Use the exact CPU recipe for the global model and the exact CPU recipe for
the primary direct model to make archived replay verifiable. Record predictions
and report per-class scores. This cohort supplies matched windows and has no
prespecified full at-risk streaming replay population. The fixed-window
comparison supplies no lead-time estimate.

For each latest-frame versus contiguous-clip contrast, report macro-F1 across all windows and per seed. Use 2,000
paired bootstrap draws of 30 validation scenes with replacement, RNG seed
2026, with all windows of a scene kept together. Reuse the scene draws across
seeds and arms, average seed-wise deltas before the percentile interval,
and report sample SD across seeds. Results are conditional on selected
checkpoints and reused validation scenes. This experiment compares use of
temporal history under a synthetic repeated-frame intervention.

GPU scope is BS2 UUIDs recorded by the launch wrapper, with project and host
locks and an enforced cutoff before 06:55 America/New_York on December 16,
2026. Runs and outputs use unique directories. No paid work, data extraction
outside the matched development cohort, or held-out scores are in scope.


## Reproduction

Use a clean checkout at `e86b8f30075cb33ab2775f38472133f55d43794a` on BS2 for
feature extraction. Set `stage` to a fresh absolute result directory and
set `source` to the full checkout hash. For each physical index and UUID shown
below use a separate tmux pane. Review smoke receipts and worker termination
before changing `smoke` to `extract` in both the argument and output path.

```bash
bash scripts/bottle-paper-worker.sh "$source" 0 GPU-e2e1e952-fb87-773e-ce18-ef4b1fe0acb6 smoke "$stage/smoke-0"
bash scripts/bottle-paper-worker.sh "$source" 1 GPU-78f61f97-3526-216d-f682-95adf299afe8 smoke "$stage/smoke-1"
```

The classifier runner used `37829dea3df0ca8fb44b5bfe0968a366bc40637f` and the
same locked training runtime as the archived CPU replication. Launch each
fit in a separate session with CUDA hidden. For the contiguous arm include the
archived run directory for replay. For the repeated arm use the two completed
shards from the same `stage`. The runner verifies digests and complete,
nonoverlapping matched positions before loading repeated-frame features.

```bash
set -a
source ~/cv_final_project/.env
set +a
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-lightning-cu128"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export WANDB_ENTITY=cv-final-project WANDB_DISABLE_CODE=true WANDB_CONSOLE=off
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
raw="$HOME/cv-bottle-raw-cache/outputs/v1"
pilot="$HOME/cv-bottle-stream-pilot/outputs/pilot"
run() { "$uv" run --project training --locked --no-sync python -u -m cv_final_project.bottle_paper_fit "$raw" "$pilot" "$@"; }
for seed in 2026 2027 2028; do
    for arch in current direct; do
        run "$stage/clip-$arch-$seed" clip "$arch" "$seed" \
            --archived "$HOME/cv-bottle-matched-transformers/outputs/$arch-$seed"
        run "$stage/latest-$arch-$seed" latest "$arch" "$seed" --repeat "$stage"
    done
done
```

Run the paired analysis at `b4fba74720eefbb5762c77f9c4ce0f0afed149a5` under
the same training environment.

```bash
"$uv" run --project training --locked --no-sync python scripts/summarize-bottle-stream-seeds.py "$stage" \
    --contrast latest-current clip-current --contrast latest-direct clip-direct
```

## Extraction qualification

The receipt root is
`/millcreek/home/sunil/cv-bottle-paper-controls-results-20261216` on BS2.
Both smoke workers passed at `e86b8f3` on the two listed RTX 4090s. Both used
PyTorch 2.11.0+cu128, Transformers 5.22.2, PyAV 15.1.0 and NumPy 2.5.5.
Each board peaked at 1,617,278,464 allocated bytes. On four training and
four validation endpoints per board, direct endpoint decoding matched the
last decoded frame of the original clip, and the original spatial pooled
features reproduced the released cache bit for bit. Two independently built
repeated clips yielded equal pooled features, all finite. The largest absolute
difference from real-clip pooling was 8.68868 on training and 8.75601 on
validation. Both smoke directories retain all decoded-frame hashes.


## Repeated-frame cache

Both production shards exited successfully, and the verified union of their
position arrays equals every matched row in order with no overlap. The ordered
int64 cohort row SHA-256 is
`cbfd35ebdfb9aff14057893446c240fdca1839a9379ce8be55b24abcbb3b5aff`.
Each shard retained FP32 spatial features and its matching destination
positions. The fits verified the serialized feature and position digests
before reassembling the views. Extraction elapsed seconds exclude model
initialization and include hashing the resulting features.

| Shard | Training windows | Validation windows | Elapsed s | Spatial NPY SHA-256 |
| --- | ---: | ---: | ---: | --- |
| `extract-0` | 16,427 | 752 | 1,855.90 | `9bacdb138041973e12fff723acf43e9c826961d5299f550fe90cf40f627d2407` |
| `extract-1` | 16,616 | 677 | 1,873.26 | `6b7caa3f31fc08bd291d7a9031aa994129dfa40855441ae42795d4fe9fb479c5` |

Both production workers measured 1,617,278,464 bytes peak CUDA allocation.
The raw plan SHA-256 is
`7f65a8a6b5df112d098ecb777cd06b5776863d6d54be7465d4fcf64fdc05dc60`.
The released real-clip pooled index SHA-256 is
`7b95873b46fc4aa5c6acbe10a086537087fad8dd8f193c066d7b088229fae49f`.
The label archive SHA-256 is
`ddc860d77396267e76f31ee5fb1efac71f8a89a78974e96b9b64722362d36844`.

## Archived real-clip replay

All current MLP reruns on BS2 reproduced the selected epoch and all 1,429
archived validation decisions. The spatial reruns began at the same first-epoch
macro-F1 as Floodcity, with first-epoch weighted validation loss differences
at most 2.6e−8. Differences in later optimization changed checkpoint selection
in two spatial seeds. The exact cause of the numerical drift was not
isolated. Use the fresh BS2 real-clip runs in the primary contrast.

| Model | Seed | BS2 epoch | BS2 macro-F1 | Archived epoch | Archived macro-F1 | Decision agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Global MLP | 2026 | 7 | [80.59%](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/k5gzd8h4) | 7 | 80.59% | 100% |
| Global MLP | 2027 | 15 | [79.95%](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/1qovs58y) | 15 | 79.95% | 100% |
| Global MLP | 2028 | 18 | [79.81%](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/lh4uni8t) | 18 | 79.81% | 100% |
| Spatial Transformer | 2026 | 20 | [82.09%](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/jw9zi9hd) | 13 | 80.96% | 88.45% |
| Spatial Transformer | 2027 | 5 | [81.53%](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/l2b2g1s5) | 5 | 81.53% | 100% |
| Spatial Transformer | 2028 | 12 | [81.53%](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/goscp2vm) | 18 | 81.68% | 91.53% |

The primary streaming replay uses 1,449 validation endpoints across 150
attempts. Its 20 additional endpoints occur in five censored attempts without
a matched future and known window target. This study's 1,429 validation rows
support comparisons of classification and per-class errors.


## Validation results

All rows use the same 1,429 matched validation windows from 30 scenes and the
three seed-specific fits. The seed columns link to W&B macro-F1 curves.
Scores and balanced accuracy are percentages. The comparison is paired by
scene across all seeds.

| Method | Seed 2026 | Seed 2027 | Seed 2028 | Mean ± SD | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Global MLP, repeated latest | [75.06](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/s663zobs) | [74.99](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/skovgfrs) | [74.06](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/wz2f8eln) | 74.71 ± 0.56 | 78.21 |
| Global MLP, real clip | [80.59](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/k5gzd8h4) | [79.95](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/1qovs58y) | [79.81](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/lh4uni8t) | 80.11 ± 0.42 | 81.75 |
| Spatial Transformer, repeated latest | [77.23](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/fv9opp20) | [76.75](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/zuhmp0jo) | [76.73](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/0k17tt13) | 76.90 ± 0.28 | 77.91 |
| Spatial Transformer, real clip | [82.09](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/jw9zi9hd) | [81.53](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/l2b2g1s5) | [81.53](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/goscp2vm) | 81.72 ± 0.33 | 82.07 |

Repeated latest frame minus real clip, in macro-F1 percentage points:

| Contrast | 2026 | 2027 | 2028 | Mean ± SD | Paired 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Global MLP | -5.53 | -4.95 | -5.75 | -5.41 ± 0.41 | [-7.87, -3.04] |
| Spatial Transformer | -4.86 | -4.78 | -4.80 | -4.81 ± 0.04 | [-6.73, -2.91] |

The repeated-frame intervention reduced macro-F1 for both architectures in
all three seeds. All three classes lost mean F1. In the global MLP, fail
recall rose from 67.23% to 67.90% while fail precision fell from 61.38% to
54.23%. The spatial model's fail precision and recall both fell.

Per-class results are means of the three seed scores in percent.

| Method | Class | Windows | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Global MLP, repeated latest | continue | 849 | 88.29 | 73.62 | 80.28 |
| Global MLP, repeated latest | fail | 352 | 54.23 | 67.90 | 60.24 |
| Global MLP, repeated latest | complete | 228 | 75.92 | 93.13 | 83.59 |
| Global MLP, real clip | continue | 849 | 88.46 | 82.41 | 85.32 |
| Global MLP, real clip | fail | 352 | 61.38 | 67.23 | 64.12 |
| Global MLP, real clip | complete | 228 | 86.65 | 95.61 | 90.90 |
| Spatial Transformer, repeated latest | continue | 849 | 84.92 | 78.92 | 81.80 |
| Spatial Transformer, repeated latest | fail | 352 | 56.52 | 65.06 | 60.45 |
| Spatial Transformer, repeated latest | complete | 228 | 87.20 | 89.77 | 88.46 |
| Spatial Transformer, real clip | continue | 849 | 87.16 | 85.79 | 86.44 |
| Spatial Transformer, real clip | fail | 352 | 65.62 | 67.14 | 66.31 |
| Spatial Transformer, real clip | complete | 228 | 91.61 | 93.27 | 92.40 |

The audit independently recomputed selected global and grid moments from
the training rows and checked them against the saved values. All three
seeds shared the normalizer within each visual condition and the global MLP
checkpoints used that condition's same global moments. Every prediction
archive passed ordered row, scene and target parity and reproduced its
reported classes from the saved probabilities.

Each run directory under the BS2 result root stores `config.json`, the
selected checkpoint, epoch history, `results.json` and `validation.npz`.
The prediction archives contain row and scene identifiers, targets, selected
classes and probabilities. The root also includes `summary-latest.json`,
`audit-latest.json` and `audit-normalization.log`. The selected epochs and
prediction payload identities are recorded below.

| Method | Seed | Epoch | Validation NPZ SHA-256 |
| --- | ---: | ---: | --- |
| Global MLP, repeated latest | 2026 | 17 | `03e456937555010a3c2f373f1abab5f90b8f970585226851bebf069dfb1d52aa` |
| Global MLP, repeated latest | 2027 | 17 | `92f36132fccaa85c136da40637c387df5ec95ff69614c1529da070e5c66c9bc4` |
| Global MLP, repeated latest | 2028 | 10 | `5ad83444f71c62fd7b1d3ee0323e4f96fff241dc96e9dfd22a6d0194d837d6d5` |
| Global MLP, real clip | 2026 | 7 | `de09c903eb115e3f91c5cb1a9d5af3de887795ec11257895304d83fd874d6a2e` |
| Global MLP, real clip | 2027 | 15 | `2b355c66ffe674f7d8823f9c2f22ce642feec1a33b55bfdc3ac1a94576266432` |
| Global MLP, real clip | 2028 | 18 | `6c5ee48a142b5eadb676f15a1e7fc60126a16fd7e699420cd09867f6a723da5d` |
| Spatial Transformer, repeated latest | 2026 | 7 | `e5323586a3c2e5008a1d1a247ce9d5a199b0736c79a8145ebb55872e83d7031d` |
| Spatial Transformer, repeated latest | 2027 | 20 | `c474c3f6e13fbdcc02bd056e64e2bdc9216de96d2a4da3c817e6f6b5e4acddf7` |
| Spatial Transformer, repeated latest | 2028 | 10 | `e7f4f3bc82e035dd59ec8399a2900aa89a5693147ba7b5cb26efbe968c09c85a` |
| Spatial Transformer, real clip | 2026 | 20 | `3b9305b89364f318ab19ee616fa6dd95dc540daeee27af2287611fa5149ae215` |
| Spatial Transformer, real clip | 2027 | 5 | `51e6cd95dbda63e5c378baa52ac7817bffcac3ddfda254559d7a52e13c32c429` |
| Spatial Transformer, real clip | 2028 | 12 | `ae656a7d106d6d3e472f0dfb9f8c3cd215448a90a87c90ce7386b13e2d662e22` |

The repeated-frame input changes temporal structure and the input
distribution of the frozen encoder together. The size of the decline
provides a sensitivity measure on this reused development cohort.
These intervals cover resampled validation scenes conditional on the
selected checkpoints. There were no held-out scores or lead-time fits in
this experiment.
