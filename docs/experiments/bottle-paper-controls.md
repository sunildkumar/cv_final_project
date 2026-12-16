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

Run the paired analysis at `cb933eb0e9c96f468915b78b98dc4dd12489a3ca` under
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
