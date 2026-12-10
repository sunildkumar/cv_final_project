# LIBERO Goal 2 feature cache for the scene expansion

## Frozen inputs and window rules

This stage supplies fixed V-JEPA 2 tokens and pooled future targets for the
bottle scale comparison. The 1× partition reuses the audited [Goal 2
development cache](bottle-dynamics-cache.md) with 140 training and 30
validation scenes. The 5× partition appends scenes 0200 through 0759 to the
original ordered training register and keeps the same validation register.
Fresh held-out scenes 0760 through 0909 are reserved until the model and
probe selections and their scoring protocol have been approved. The 30
original test scenes are excluded. Each new scene contributes all five
recorded attempts to the cache planner.

The dense current cutoffs are `15 + 20k` at 20 Hz through the last cutoff
with both clips available. The current clip spans `[t-15, t]` and the future
clip spans `[t+25, t+40]`, inclusive. Dense windows include attempts without
a detected grasp and are used during development. Event windows use cutoffs
0.2, 0.4, 0.8, 1.6 and 2.0 s before observed release. Event evaluation
requires a measured label and complete current and future windows at all
five leads. Both arms share the same membership across leads. The planner
derives the anchors anew from the sealed collection rows.

The frozen encoder is `facebook/vjepa2-vitl-fpc64-256` at revision
`b3c1679b7c34d3255ef3547f27c7b226aefab26f`. It uses checkpoint-owned
preprocessing, native 16-frame clips, SDPA and BF16 autocast at a maximum
batch of four on the RTX 3090 extraction profile. Current storage is
FP16 in native 2,048 × 1,024 token order. Both clip means are FP32. The
encoder is frozen and the extraction has no model fitting or random seed.
The locked runtime uses uv 0.11.17 and lock SHA-256
`f6e60c32fcc744dc69b499b242f151e9c9090842bb99a846ce1f8d1944433fc7`.

The scale planner verifies the producer's manifested scene register, exact
five-attempt membership, role, plan identity, 20 Hz camera geometry and
checksum before accepting a chunk. The encoder verifies each source video
hash and its intra-only cadence and frame bounds. The cache audit rehashes
all payloads and checks representative clips by removing every source frame
after the cutoff and decoding the remuxed prefix. The index also rejects
repeated scene groups and initial-state hashes across partitions. Each
part is sealed before it enters a published index. The original cache is
referenced directly and its five-file freeze receipt was reverified.

## GPU qualification and a numerical discrepancy

The exact #73 development smoke plan, SHA-256
`1d5e76121498a89639b090c88ecfcb679eaec0af9a28b9bee1ccf88905d0e7cb`,
was replayed on `bumbershoot2` GPU 1, an RTX 4090 with driver 560.35.05.
The seven-attempt fixture produced 86 current/future pairs from 119 unique
clips. All 119 decoded RGB hashes agreed with the 3090 smoke. The inherited
oracle audit matched all 40 RGB clips across both arms of 20 event pairs.
Ten current event remuxes and four dense remuxes passed exactly. Oracle
event pools matched the 4090 outputs exactly. The maximum FP32 mean error
from stored FP16 tokens was 0.000301361 on the checked anchors. All payloads
were rehashed. The runtime recorded PyAV 15.1.0, NumPy 2.5.5, PyTorch
2.11.0+cu128 and Transformers 5.22.2.

The old 3090 smoke and old 3090 production cache had bitwise identical
tokens and both pools for all 86 pairs. The 4090 replay had bitwise identical
event tokens and a maximum event pooled absolute component difference of
3.815e-6 relative to the old 3090 production cache. Across all pairs, the
maximum token component difference was 20.367, maximum token relative RMS
was 11.60% and minimum token cosine was 0.99328. The corresponding current
pool extrema were 0.17374, 1.18% and 0.999931. Median token difference was
zero. The worst token example, scene 0000 attempt 4 at frame 135, was in
the final batch of three clips. On the 4090, an identical repeat was exact.
Reversing clip order changed the six clips that switched between full and
partial batches. Rotating one slot changed the two that switched batch
cardinality. Single-clip batches changed every clip on that attempt.

The #74 fixed Transformer replay on CPU FP32 quantified the effect on
forecast gain over persistence. Values are mean squared error in pooled
embedding units squared, averaged across 67 dense pairs from the seven
fixture attempts. The gain subtracts forecast MSE from persistence MSE.

| Extraction GPU | Forecast MSE | Persistence MSE | Gain |
| --- | ---: | ---: | ---: |
| RTX 3090 | 0.01544749 | 0.03173552 | 0.01628803 |
| RTX 4090 | 0.01543967 | 0.03171307 | 0.01627340 |

The maximum per-pair gain shift was 0.00173107, with no sign changes in
the sample. All maximum forecast, persistence and gain deltas on the 20
event pairs were within 1.12e-8. These checks motivated retaining the RTX
3090 batch profile throughout production. The 4090 run was a qualification
fixture. Before it processed any expansion data, the queue was stopped and
the device was released to the collection stage.

The same fixture completed on `bumbershoot1` GPU 3 at 21:39:54 UTC. All
seven records matched the prior 3090 run, including all 119 decoded RGB
fingerprints and 21 rehashed identical token and pooled payloads. The
training cache worker started on that board after this exact check.

## First production chunk

The producer manifest `train/worker-4/part-00/manifest.jsonl` has SHA-256
`a54443cac5ae990a213a63c3a77d6d5be843b5f116087e637096eb7066ed9867`.
It supplies all 70 attempts from 14 scenes. An independent replay of the
raw frame ranges found 738 dense pairs, including 507 without a detected
grasp, and 155 event pairs from 31 eligible attempts. Twenty eligible
attempts were stable. Dense and event schedules share seven current
cutoffs, leaving 886 persisted token rows from 1,174 unique clips across
both arms. The CUDA worker held the GPU for 249 seconds and exited zero
at 22:04:56 UTC. All 210 per-attempt payloads were rehashed. Ten event
prefixes and four dense prefixes retained their RGB fingerprints and
the largest FP16-token mean difference from its FP32 cache value was
0.00017929.

## Completed development cache

The 40 expansion parts cover every declared scene from 0200 through 0759.
The independent raw-window audit agreed with every stored dense and event
index and with the producer's 1,214 eligible attempts, including 855 stable
attempts. The 5× train and fixed validation cache have the following
membership. A row shared by the dense and event schedules is stored once.

| Partition | Scenes | Attempts | Dense pairs | Dense pairs without grasp | Event pairs | Stored rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original train | 140 | 700 | 7,309 | 4,914 | 1,605 | 8,836 |
| Added train | 560 | 2,800 | 29,614 | 20,567 | 6,070 | 35,395 |
| Expanded train | 700 | 3,500 | 36,923 | 25,481 | 7,675 | 44,231 |
| Fixed validation | 30 | 150 | 1,485 | 897 | 405 | 1,869 |

The added training parts decoded and encoded 46,775 unique clips. The audit
rehashed all 8,400 payload files and verified 160 dense and 400 event RGB
prefix remuxes exactly. Maximum absolute error for the checked token means
was 0.000305176. The 40 GPU workers exited zero. GPU 3 encoded 36 parts
and GPU 1 encoded four. Their lease totals were 9,564 and 1,209 seconds,
respectively, for 2.9925 RTX 3090 GPU-hours. GPU 1 was returned to collection
at 00:35:55 UTC. The final encoder exited at 00:50:37 UTC, the 700-scene
index passed the independent audit and was released at 00:51:12 UTC, and
GPU 3 was confirmed idle with both leases released at 00:51:45 UTC on
December 10, 2026. The fresh held-out cache was unopened at development
release.

## Reproduction

The cache and receipts live at
`/millcreek/home/sunil/cv-bottle-scale-cache/outputs/scale-v1`. Use a clean
normal checkout of source `4fe5ffa0b3ad93c11b07d9434dd64a4f8fcbe32a`.
Use the independent membership audit from a separate report checkout to
recompute the dense and event indices from the producer rows and verify
each producer and cache manifest against the final index.
The worker admits only the named physical GPU UUID and acquires both
project and host locks before invoking the encoder. Give each board a
separate tmux session and use only explicitly released boards. A part claim
is created atomically after the producer publishes its seal.

```bash
root="$HOME/cv-bottle-scale-cache"
head=4fe5ffa0b3ad93c11b07d9434dd64a4f8fcbe32a
producer="$HOME/cv-bottle-scale-data/outputs/scale-v1"
old_footage=$(realpath "$HOME/cv-bottle-data/outputs/production")
old_cache="$HOME/cv-bottle-dynamics-cache/outputs/development-a4a47ef.xpIUgI/development"
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
stage=/path/to/new-stage
mkdir "$stage"
cd "$root"
git switch --detach "$head"
sha256sum -c "$old_cache/cache-freeze.sha256"
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-encoder-parallel-cu128"
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$root/src"
scale_cli() {
    "$uv" run --project "$root/encoder-cu128" --locked --no-sync python \
        -m cv_final_project.video.bottle_scale_cache "$@"
}
scale_cli index "$old_footage/manifest.jsonl" "$old_cache" "$stage" 140 \
    --role development --output "$stage/development-index-140.json"
tmux new-session -d -s bottle-scale-replay-train-3 \
    "bash '$root/scripts/bottle-scale-cache-worker.sh' development '$producer' '$stage' 3 '$head' 40 > '$stage/worker-3.log' 2>&1"
# After all 40 train parts have an audited seal.
scale_cli index "$old_footage/manifest.jsonl" "$old_cache" "$stage" 700 \
    --role development --output "$stage/development-index-700.json"
"$uv" run --project "$root/encoder-cu128" --locked --no-sync python \
    /path/to/report-checkout/scripts/audit-bottle-scale-membership.py \
    "$producer" "$stage/development-index-700.json" "$stage/development-membership-audit.json"
```

After selection clearance, verify the approved absolute-path checksum
receipt. Use the same cache worker for the 12 fresh held-out parts. It
verifies the receipt before opening the reserved role and before every
encoder admission.

```bash
selection_freeze=/path/to/approved/selection-freeze.sha256
sha256sum -c "$selection_freeze"
tmux new-session -d -s bottle-scale-replay-test-3 \
    "bash '$root/scripts/bottle-scale-cache-worker.sh' test '$producer' '$stage' 3 '$head' 12 '$selection_freeze' > '$stage/test-worker-3.log' 2>&1"
# After all 12 held-out parts have an audited seal.
sha256sum -c "$selection_freeze"
scale_cli index "$old_footage/manifest.jsonl" "$old_cache" "$stage" 150 \
    --role test --output "$stage/test-index-150.json"
"$uv" run --project "$root/encoder-cu128" --locked --no-sync python \
    /path/to/report-checkout/scripts/audit-bottle-scale-membership.py \
    "$producer" "$stage/test-index-150.json" "$stage/test-membership-audit.json"
```

The 1× index SHA-256 is
`8ccf47a18abf7a4d19eb3a834987a933e85a9f26c5cbabefd5f3602580150cdb`.
The qualification files and their bounded diagnostic commands are in `smoke/`.

| Artifact | SHA-256 |
| --- | --- |
| `smoke/audit.json` | `86cfeef475945e72307379cd70fe3ae375522569e7a2f9b2bf430728e67139f5` |
| `smoke/cross-cache-audit.json` | `627f0f6847871aca499a14a43f5d603d2685b247b60d56278789b37ff23d9542` |
| `smoke/grouping-audit.json` | `92a8d103050c1b01013bb4c652f0a08b23199595b012dae56e8f790fe0597b56` |
| `smoke/forecast-parity.json` | `8798b7729cba4acd4fb4c69a87849e40c496b1d75208c627be352b2e07a1b1a0` |
| `smoke-bs1-gpu3/exact-parity.json` | `58babc13f114d4ae5d507c4e052d6daeca0a82ba529c6a389d4d81684e4b3bc1` |
| `development/worker-4/part-00/seal.json` | `46aba74ca91bf4ddd1071cefc19abf5b80f71eaf571d1a4ef16ed3891d7b4e82` |
| `first-part-independent-audit.json` | `e29a9d86191244169e0ebff34130cf268338053b84c4f9d759e9b8c7ae1f2d29` |
| `development-index-700.json` | `9c109c52c064aa16ca05526790c35be3660be8220c091f4cf748db173d53bad2` |
| `development-membership-audit.json` | `a1c14ab764a8c8149903722e7170f956a9db2a1c3d731fbad1ca0c2be4b8898a` |
| `development-feature-summary.json` | `7f9e48ee2a2f1463739fa63c37260807700338eefb007504ea863c88abf36208` |
| `development-release.sha256` | `1124f62390426df6e6c5af34c223ccd5d4b46f4d66311d3e6475b90ece0febcf` |

The focused CPU command `make test PYTEST_ARGS='-q tests/test_bottle_scale_cache.py
tests/test_bottle_dynamics_cache.py tests/test_bottle_oracle.py'` passed eight
tests. An initial publication failed because the path API called for a
hard link used an unavailable method. The retry used `Path.hardlink_to` and
the tests verified that a published index or plan cannot be overwritten.
The first CPU forecast diagnostic saw an empty environment because tmux did
not import the runtime variable. The successful retry set it in the tmux
command. The first GPU 3 payload-check command used a hashing API absent
from the host's default Python. The retry read each payload with the
available standard library and verified all 21 digests. These errors
occurred outside GPU production.
