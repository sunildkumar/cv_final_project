# LIBERO Goal 2 frozen token and future-target cache

## Dataset and window contract

The [collection](https://github.com/sunildkumar/cv_final_project/pull/72) supplies all 1,000 Goal 2 attempts from
200 scenes. The raw manifest SHA-256 is
`1add7bc382e4d35a5913178346004ed52ecbd209f25245aaa194c4a94978e6db`.
The collection acceptance receipt SHA-256 is
`12b60a5b228ded2b5a6c534aa582d59747856ea4db98800227a6193267add164`.
The [oracle comparison](libero-bottle-oracle.md) supplies the exact scene split
and evaluation membership. Its frozen plan SHA-256 is
`409b9a47753531bc94b3946867924bb42f67eabc3d1e2db8468bae46c965ce7d`.
The development planner independently recomputes the scene hash ordering and
checks each oracle episode against the release, label, video digest and frame
bounds in the collection.

For a current cutoff at frame \(t\), model input is the 16 consecutive native
agentview RGB frames \([t-15,t]\). The target is the mean embedding of
\([t+25,t+40]\), a 2 s shift at 20 Hz. Dense development cutoffs follow
\(t=15+20k\) wherever both clips are available. They span the recorded
trajectory without conditioning on grasp, release, or a measured label. The
one-second stride bounds GPU work and storage. It omits intervening cutoffs and
does not balance episodes of differing duration. Attempts with no detected
grasp contribute pairs when they have enough footage.

Evaluation uses an episode's five exact oracle cutoffs in the order 0.2, 0.4,
0.8, 1.6 and 2.0 s before release. The evaluation intersection requires a
measured label and complete clips across both arms and all leads. The reserved
test cache contains only these event rows. Event-aligned evaluation requires a
retrospective release timestamp.

## Encoder and artifacts

Encoding ran from source `a4a47efb7930537d595e702121625568ba193fb5` on
`bumbershoot1` with RTX 3090s and NVIDIA driver 580.178.04. It uses
`facebook/vjepa2-vitl-fpc64-256` at revision
`b3c1679b7c34d3255ef3547f27c7b226aefab26f`, checkpoint-owned spatial
preprocessing, dynamic 16-frame input, SDPA, CUDA BF16 autocast and batches of
at most four clips. The CUDA environment uses uv 0.11.17 and encoder lock
SHA-256 `f6e60c32fcc744dc69b499b242f151e9c9090842bb99a846ce1f8d1944433fc7`.
The smoke worker recorded PyAV 15.1.0, NumPy 2.5.5, PyTorch 2.11.0+cu128
and Transformers 5.22.2.
The encoder decodes each original video once, verifies its SHA-256, intra-only
encoding, geometry, cadence and exact frame count, and encodes each unique clip
once per episode. Current and future means are computed in FP32 before casting
the current tokens for storage. Cache extraction is a deterministic frozen
forward pass with no fitting or model seed. Scene assignment uses seed 2026.

Each role has a frozen `plan.json` and one `shard-NN/cache.json` per completed
worker. Shard jobs are balanced by the number of unique clips and retain the
scene membership from the plan. An episode record provides dense row indices,
oracle evaluation row indices, both exact cutoff lists, and SHA-256 hashes for
the original video, decoded clips and feature files. Per-episode NPY files map
the row indices to current tokens `[rows,2048,1024]` in FP16, current means
`[rows,1024]` in FP32 and future means `[rows,1024]` in FP32. Tokens use the
encoder's native order over an 8 × 16 × 16 time and space grid. If a dense and
event cutoff coincide, both reference the same feature row. The shard manifest
is published atomically after all episode files are flushed and hashed.

The artifact root is
`/millcreek/home/sunil/cv-bottle-dynamics-cache/outputs/development-a4a47ef.xpIUgI`.
The frozen development plan has SHA-256
`977583d61305ce9334932d73b6d1419766e3790539f8ae2dfe9cc4ade3717c13`.

| Development split | Scenes | Attempts | Dense pairs | Dense pairs without a detected grasp | Event pairs | Unique pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 140 | 700 | 7,309 | 4,914 | 1,605 | 8,836 |
| Validation | 30 | 150 | 1,485 | 897 | 405 | 1,869 |

The production audit confirmed the counts in the frozen development plan. The cache contains
14,316 unique clips across the current and future windows and approximately 44.9 GB
(decimal) of current token payload before NPY headers.

For attempts with a detected grasp, dense training cutoffs include 762 before
grasp, 798 at or after grasp and before any observed release, and 835 at or
after release. The corresponding validation counts are 186, 191 and 211.
The median numbers of dense pairs per attempt are 13 in train and 11 in
validation. Each episode's final dense future ends within 19 frames of the
last recorded frame.

## Qualification

The focused CPU tests passed with
`make test PYTEST_ARGS='-q tests/test_bottle_dynamics_cache.py tests/test_bottle_oracle.py'`
(six tests). They check scene-role disjointness, dense windows for unlabelled
attempts, lead ordering, footage bounds and rejection of altered oracle rows.

The development-only smoke plan
`1d5e76121498a89639b090c88ecfcb679eaec0af9a28b9bee1ccf88905d0e7cb`
encoded 119 unique clips from seven attempts, including missed grasps and
measured positive and negative outcomes. GPU 0 held both the host and shared
project locks from admission at 19:26:34 UTC through exit code 0 at 19:27:25 UTC
on December 9, 2026. The audit rehashed every token payload. All 40 comparison
clips matched the oracle's decoded RGB hashes. A positive and negative attempt
each reproduced all five current RGB clip hashes after remuxing away every
frame after the respective cutoff. The same remux check passed for both arms
of the first and last dense pairs of a missed-grasp attempt.

Compared with the existing oracle development cache, pooled embeddings had
maximum absolute component error `3.814697e-6` and minimum cosine similarity
`0.99999988`. The maximum absolute component error when reconstructing the
FP32 mean from the saved FP16 current tokens on the representative comparison
clips was `0.000301361`. The smoke evidence is in `smoke/audit-dense.json`.
The acceptance bounds are absolute component error ≤0.02 and cosine similarity
≥0.9999 across exact oracle pools, and absolute component error ≤0.001 for
representative stored-token means. This verifies the cache and causal frame
construction. Forecast quality is evaluated separately.

## Production development

Four workers started at 19:28:02 UTC on December 9, 2026 and exited with
code zero between 19:44:32 and 19:44:41 UTC, approximately 66 GPU-minutes
in total. The finished shards contain 212, 212, 213 and 213 attempts.
Both lock files for each RTX 3090 were verified released after exit.
Per-shard admission receipts, logs and output are under `development/`.

The production audit recomputed all hashes for tokens and pooled features and
verified all 4,020 exact oracle RGB clips from 402 development attempts.
The largest absolute pooled difference from the oracle was `3.814697e-6`
and the minimum cosine was `0.99999982`. Development train and validation
required 11,763 and 2,553 unique encodes, respectively. The development audit
SHA-256 is `ac5784a99e1d3239424cdea33951ff2b5b99d486991c3da7bef171b417577a2a`.
The five-file `development/cache-freeze.sha256` manifest has SHA-256
`a5ebf8d3dfe5440963ebc4a23a746ae55642c5f000651eb21eecc85adae174cf`.
The test plan and cache were absent when the development gate was released.

## Held-out test

The test stage began after the parent approval and verification of fixed
checkpoints and probes. The selection SHA-256 manifest
`e97b7f3805b2e99bca722efd8eab94d5e7f543215f3f491fda2889d657c7796c`
verified again after all four test workers exited. Test planning preserved 60
exact oracle attempts and 300 event pairs. Its plan SHA-256 is
`c9747397ec7c39c328d1061eb4eb82e9836491eca3ce11956d866210854713c1`.
The workers started at 20:21:56 UTC and all exited zero between 20:22:46 and
20:22:48 UTC. All four RTX 3090s released both locks and returned to idle.

The test audit rehashed all token and pooled feature payloads and matched all
600 exact oracle RGB clip fingerprints. Ten representative current clips also
matched after removing every frame beyond the cutoff. Oracle pool comparison
gave a maximum absolute component error of `3.814697e-6` and minimum cosine
`0.99999982`. Recomputing current means from stored FP16 tokens on the two
representative positive and negative attempts gave maximum absolute error
`0.000175476`. The audit SHA-256 is
`363e9b9be133652224260e569dbe3e3ac39515449116c3ff6e5574c2f55a4b38`.
The five-file `test/cache-freeze.sha256` manifest has SHA-256
`3ffe783493694d2055a398d50a92e7b2342dfaec7f3dabd49653a5551ab27167`.
The verified checksum manifest was published at 20:23 UTC and handed to the
scorer for the fixed-selection evaluation.

## Reproduction

Use a separate clean checkout from the pinned encoder source on
`bumbershoot1`. The prior source and datasets are mounted on Millcreek.
The launcher verifies the host, source, physical GPU UUID, idle occupancy
and two exclusive GPU locks. It emits per-worker admission and exit receipts.
Run each background worker in its own tmux session and confirm that it releases
both leases after exit. Verify frozen input hashes before encoding.

```bash
source=a4a47efb7930537d595e702121625568ba193fb5
encoder="$PWD"
producer=$(realpath "$HOME/cv-bottle-data/outputs/production")
oracle=$(realpath "$HOME/cv-bottle-oracle/outputs/production-f370d37.JWsvHZ")
stage=$(mktemp -d "$encoder/outputs/bottle-dynamics-cache-replay.XXXXXX")
mkdir "$stage/smoke" "$stage/development"
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-encoder-parallel-cu128"
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$encoder/src"
cache_cli() {
    "$uv" run --project "$encoder/encoder-cu128" --locked --no-sync python \
        -m cv_final_project.video.bottle_dynamics_cache "$@"
}
cache_cli plan "$producer/manifest.jsonl" "$oracle/plan.json" \
    "$stage/smoke/plan.json" --role development --shards 1 --smoke
cache_cli plan "$producer/manifest.jsonl" "$oracle/plan.json" \
    "$stage/development/plan.json" --role development --shards 4
tmux new-session -d -s bottle-replay-smoke \
    "bash scripts/bottle-dynamics-cache.sh development '$stage/smoke/plan.json' '$producer' '$stage/smoke' 0 0 '$source' > '$stage/smoke/encode.log' 2>&1"
```

After the smoke exits, use `scripts/audit-bottle-dynamics-cache.py` from the
report revision for the causal remux and oracle parity audit. The same audit
validates the completed production role. Keep the executed encoder source
pinned while running the audit script from a separate checkout.

```bash
role=development
audit_script=/path/to/report-checkout/scripts/audit-bottle-dynamics-cache.py
"$uv" run --project "$encoder/encoder-cu128" --locked --no-sync python "$audit_script" \
    "$stage/smoke/plan.json" "$stage/smoke" "$oracle/plan.json" \
    "$oracle/development/cache" "$stage/smoke/audit.json" --footage "$producer" --hash-tokens
for index in 0 1 2 3; do
    tmux new-session -d -s "bottle-replay-dev-$index" \
        "bash scripts/bottle-dynamics-cache.sh '$role' '$stage/$role/plan.json' '$producer' '$stage/$role' '$index' '$index' '$source' > '$stage/$role/shard-0$index.log' 2>&1"
done
```

After all four workers finish, pass `"$stage/development/plan.json"`,
`"$stage/development"`, `"$oracle/plan.json"`, `"$oracle/development/cache"`
and `"$stage/development/audit.json"` to the same audit, with
`--hash-tokens`. After independent approval of the fixed model and probe
selections, verify their absolute-path SHA-256 receipt and repeat for test.

```bash
selection_freeze=/path/to/approved/selection-freeze.sha256
sha256sum -c "$selection_freeze"
mkdir "$stage/test"
install -m 0444 "$selection_freeze" "$stage/test/selection-freeze.sha256"
cache_cli plan "$producer/manifest.jsonl" "$oracle/plan.json" \
    "$stage/test/plan.json" --role test --shards 4
for index in 0 1 2 3; do
    tmux new-session -d -s "bottle-replay-test-$index" \
        "bash scripts/bottle-dynamics-cache.sh test '$stage/test/plan.json' '$producer' '$stage/test' '$index' '$index' '$source' > '$stage/test/shard-0$index.log' 2>&1"
done
```

After all test workers exit successfully, verify the selection receipt again
and audit the fixed test cache.

```bash
sha256sum -c "$stage/test/selection-freeze.sha256"
"$uv" run --project "$encoder/encoder-cu128" --locked --no-sync python "$audit_script" \
    "$stage/test/plan.json" "$stage/test" "$oracle/plan.json" \
    "$oracle/test/cache" "$stage/test/audit.json" --footage "$producer" --hash-tokens
```
