# Aligned Task 3 inputs and a static scene control

The question for this engineering check is whether the monitor can compare
video, latest-frame and initial-scene inputs over the same episodes without
letting the static control identify an attempt. No model fitting, threshold
selection or W&B runs occur here.

At collection revision recorded in each receipt, moderate scenes include a
lossless reset RGB array. Check its raw pixel SHA-256 against every receipt.
The older corpus retained the raw digest but only compressed video pixels.
Use decoded frame zero of attempt zero for every attempt in that scene.
This prevents attempt-specific compression differences. Compression and
possible codec dependence on later frames of the canonical video remain
limitations of the older control. The two sources are recorded separately.

Both image paths use DINOv2 Large CLS at revision
`47b73eefe95e8d44ec3623f8890bd894b6ea2d6c`. Reset stores a single row per
episode. Each merge checks exact reset RGB and embedding hashes within each
scene. Latest-image DINO takes the last frame of each complete 16-frame
clip. V-JEPA 2 averages encoder tokens on the same clips. Both discard a
trailing partial clip. Eligibility and terminal-frame masking are handled
by training. All outputs use 1,024 float32 features. NPZ provenance and
payload hashes are rechecked before publishing manifests.

## Reproduction

On Bumbershoot2 with a leased GPU, use checkout `ac9e6f2` in
`~/cv-task3-moderate-cache`. GPU 1 is an RTX 4090. The three moderate
workers may run together under one lease. Logs are in
`~/moderate-original-reset.log` and `~/moderate-cache-{vjepa,dino,reset}.log`.

```sh
uv sync --locked --project encoder-cu128
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
cache() { uv run --locked --no-sync --project encoder-cu128 python -m cv_final_project.task3_cache "$@"; }
cache ~/cv-task3-pilot/outputs/production outputs/original reset --expected 1000
root=~/cv-task3-moderate/outputs/production
for encoder in vjepa dino reset; do
  cache "$root" outputs/production "$encoder" --expected 1000 --batch-size 4 --follow
  cache "$root" outputs/production "$encoder" --expected 1000 --merge
done
```

Each encoder directory contains manifest.jsonl with episode identity, scene
split, source digests, checkpoint revision, pooling and relative NPZ path.

## Original control

All 1,000 reset rows matched the existing V-JEPA and DINO manifests on
episode identity, scene, split, frame geometry, success timing and source
digests. There were 200 distinct scenes, split into 700 train, 150 validation
and 150 test attempts. Every scene had identical reset embeddings across
its five attempts. The original reset manifest SHA-256 is
`5d0a5c55bdca16d939d21de162f2bc287a5f5d91313a6b9cb3ce6afbbb34f6e8`.

At the execution revision the progress log printed available complete
video clips even for reset. Each reset NPZ actually stores exactly one
embedding. A later reporting fix prints one for reset.

## Moderate collection

All three merges completed at `ac9e6f2`. The manifests agreed on all
1,000 episode IDs, scene and split assignments, timing, video and receipt
digests. The 200 distinct scene hashes correspond to 700 train, 150 validation
and 150 test attempts. Every reset matched the recorded raw pixel hash and
each scene had exactly one distinct reset embedding across its five attempts.
The temporal counts include all complete clips before monitor eligibility
masking. These are integrity checks and say nothing about predictive accuracy.

| Input | Episodes | Feature rows | Manifest SHA-256 |
|---|---:|---:|---|
| V-JEPA 2 | 1,000 | 27,042 | `f27d3414a7d1a55b5d28889704899b625811a6e13ae0b8ffbe872458c79c7262` |
| Latest DINO | 1,000 | 27,042 | `cf9cd206045ff844c64e0d6cb9ae44770ea1cb7647f24041dcfd10f046b4e1e0` |
| Reset DINO | 1,000 | 1,000 | `045578969b9066377618d727e1aea32e9eb01a3aa10af2a462f14db3ce4bb6b0` |

V-JEPA 2 revision was `b3c1679b7c34d3255ef3547f27c7b226aefab26f`.
