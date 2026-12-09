# Matched actual-future oracle for LIBERO Goal 2

## Question and frozen protocol

Does observed video at a fixed future offset add information about stable
upright placement beyond video available at a pre-release cutoff? The endpoint
is the collection's audited binary stable upright supported placement at
release +2.0 s. Release is retrospectively detected from simulator contacts.
The lead times define an event-aligned evaluation and require a known release
time to construct. Oracle inference uses actual future RGB.

- **Data.** New LIBERO Goal 2 collection from the bottle-data study. Each group
  is one independently generated initial scene. Freeze the receipt manifest
  and rank all group IDs by SHA256 of the UTF-8 string `2026:<group_id>` before
  filtering. Assign the first 70% to train, the next 15% to validation and
  the remaining 15% to test, rounding both boundaries down. Require both
  labels per split. An episode must have a measured target, 16 native frames
  ending at each current cutoff, and 16 frames ending at each oracle cutoff.
  Use the intersection across all arms and leads. Report attrition by reason.
- **Inputs.** Agentview, 256 × 256, contiguous 20 Hz. Cutoffs are
  `release_frame - [4, 8, 16, 32, 40]` at 0.2, 0.4, 0.8, 1.6 and 2.0 s
  before release. The oracle cutoff is always exactly 40 frames later than
  the current cutoff. Both 16-frame clips end inclusively at their own
  cutoff. Decode the original frame indices and verify constant timestamps,
  exact frame counts, SHA256, and intra-only encoding. The latest oracle frame
  ranges from release to release +1.8 s. The label requires stability across
  frames `release +31` through `release +40`. The 0.2 s and 0.4 s oracle clips
  contain six and two frames of this assessment window, respectively. The
  primary 0.8 s oracle clip ends at `release +24`, before the window opens.
- **Encoder.** Frozen `facebook/vjepa2-vitl-fpc64-256` at
  `b3c1679b7c34d3255ef3547f27c7b226aefab26f` in evaluation mode. Use its
  spatial preprocessing and dynamic 16-frame encoder path with SDPA and
  BF16 CUDA autocast. Mean-pool all encoder tokens in FP32. There is no
  predictor or interpolation in feature extraction. Audit clip bounds and
  fingerprint decoded inputs and original video files.
- **Matched arms.** Current-only receives `[current, current]`. Oracle
  receives `[current, actual_future]`. Both use the same linear head with
  `2D+1` trainable parameters and the same fitting and selection procedure.
  The duplicate baseline has a lower maximum possible feature rank because
  it receives one unique vector, though the observed ranks can be equal
  when the sample size is smaller than either rank bound. Report centered
  training ranks for both arms. A diagnostic future-only arm receives
  `[actual_future, actual_future]`.
  Report the no-information baselines, BA 0.5 and AP equal to prevalence.
- **Fitting budget and selection.** One deterministic zero-initialized CPU
  logistic fit per lead, arm and L2 coefficient in {0.01, 0.1, 1.0}, for 45
  fits. Fit featurewise scaling on train only (standard deviation floor
  1e-6). Optimize inverse class-frequency balanced BCE plus
  `lambda ||w||² / 2` with full-batch Adam for 150 updates. Use learning rate
  0.03 and Adam defaults. Evaluate at initialization and after each update.
  Select once by lowest unweighted validation BCE, with ties favoring
  stronger L2 and earlier updates. Choose each arm/lead's logit decision
  threshold to maximize validation balanced accuracy, then choose the
  smallest absolute threshold and finally the larger threshold in a tie.
  Candidates are observed validation logits plus all-positive (smallest
  logit) and all-negative (next representable value above largest logit)
  boundaries and zero. Save checkpoint weights, scaling, and thresholds
  before reading the test feature cache. Log train/validation losses and
  selection to W&B. The classifier has no pixel regression objective.
- **Primary comparison.** Oracle minus current-only balanced accuracy at
  0.8 s on the sealed test split. Also report absolute BA, AP, prevalence
  and counts, and differences over the full lead range. Success is the
  positive label. AP is the noninterpolated precision-recall step area with
  ties grouped. Use one paired 2,000-replicate scene bootstrap across arms
  and leads (PCG64 seed 2026, percentile 95% intervals). Keep all attempts
  for a sampled scene. Skip and count draws without both labels. This
  quantifies sampling uncertainty over observed scenes for the fixed
  selected heads. It does not quantify fitting or simulator variation.

Protocol established before production receipt or test-score access.

## Hardware and clip qualification

The collection agent sealed the 15-attempt, three-scene RTX 3090 smoke manifest
with SHA-256 `7079ae2f631dc413f19b55338bdf5df3cd7e8f086ebc38d5a0eb935c020f480c`.
An independent audit reconstructed the grasp onset, release onset and +2 s
endpoint from the raw observables for all 15 attempts. It verified the receipt,
RGB geometry, exact zero-based 20 Hz timestamps, all-I-frame encoding, and
video and observables hashes. Seven attempts qualified for the shared clip
intersection (3 positive, 4 negative). For one positive and one negative
attempt, all five current clips matched pixel for pixel after remuxing their
MP4s to remove all frames after each current cutoff.

The encoder at source `f370d37be360e3de82867212cdbba2f1b8b2a389` processed both
attempts on the RTX 4090 at `bumbershoot2` GPU 1 (driver 560.35.05). PyAV
15.1.0, NumPy 2.5.5, PyTorch 2.11.0+cu128 and Transformers 5.22.2 produced 20
finite nonconstant 1,024-dimensional clip embeddings. The float32 cache shape
was `[2, 2, 5, 1024]`. All ten clip fingerprints per attempt were distinct and
the cache round-trip checks passed. Both GPU locks were released after exit.
These two attempts belong to the separate smoke collection and supplied no
production fit or test scores.

To reproduce the qualification on the project servers, run the independent
raw-data audit and then call the same encoder used for development. The smoke
fixture uses one verified attempt per label and does not apply the production
scene split, which requires both labels in each partition. The audit script
and evidence are in `/millcreek/home/sunil/cv-bottle-oracle/outputs/` on
`bumbershoot2`. `smoke-audit-f370d37/cache/features.npz` has SHA-256
`b4c7e90e439d6302ecbc368727b02ade5768dbd1516dc0a4e4a22da24954eab9`.

```bash
python outputs/audit_smoke.py \
  ../cv-bottle-data/outputs/smoke/manifest.jsonl outputs/smoke-audit-replay
python -m cv_final_project.video.bottle_oracle_cache encode \
  outputs/smoke-audit-replay/fixture-plan.json ../cv-bottle-data/outputs/smoke \
  outputs/smoke-audit-replay/cache --role development --batch-size 4
```

## Production freeze

The [collection study](https://github.com/sunildkumar/cv_final_project/pulls?q=is%3Apr+goal2+bottle)
accepted 1,000 attempts from 200 independently generated starts. Its audited
manifest SHA-256 is
`1add7bc382e4d35a5913178346004ed52ecbd209f25245aaa194c4a94978e6db` and the
acceptance receipt SHA-256 is
`12b60a5b228ded2b5a6c534aa582d59747856ea4db98800227a6193267add164`.
The frozen dispatch allocated 28 train, six validation and six test scenes
on each collection worker. The oracle independently checked all 1,000
attempt IDs, original device assignments, split membership, and eligibility
counts against the collection audit. The cross-arm intersection contains
462 attempts. The 140/30/30 designated scene split and eligible episode
membership are in `plan.json`, frozen before encoding with SHA-256
`409b9a47753531bc94b3946867924bb42f67eabc3d1e2db8468bae46c965ce7d`.
The development cache has 402 planned attempts, including 321 train
(218 positive and 103 negative) and 81 validation (57 positive and 24 negative).

The experiment runs on `bumbershoot2` from `~/cv-bottle-oracle` at
`f370d37be360e3de82867212cdbba2f1b8b2a389`. The run artifacts are at
`/millcreek/home/sunil/cv-bottle-oracle/outputs/production-f370d37.JWsvHZ`.
Use the repository's locked training and encoder runtimes. The encoder
used uv 0.11.17 and encoder lock SHA-256
`f6e60c32fcc744dc69b499b242f151e9c9090842bb99a846ce1f8d1944433fc7`.
The GPU wrappers verify the physical device and both lock conventions.
The CPU wrapper uses the project W&B team `cv-final-project`. Environment
paths and the exact stage order are in `outputs/RECOVERY.md` on the host.

```bash
cd ~/cv-bottle-oracle
stage="$PWD/outputs/production-f370d37.JWsvHZ"
producer=/millcreek/home/sunil/cv-bottle-data/outputs/production
head=f370d37be360e3de82867212cdbba2f1b8b2a389
sha256sum -c "$stage/production-freeze.sha256"
bash outputs/gpu_stage.sh development "$stage/plan.json" "$producer" \
  "$stage/development" "$head"
test ! -e "$stage/test/cache"
bash outputs/cpu_stage.sh fit "$stage/plan.json" "$stage/development/cache" \
  "$stage/fitted" --wandb online
```

These commands use fresh stage directories for a reproduction. The held-out
encode requires the selection checksum receipt. The receipt is generated only
after independent verification of the fitted states and validation results.
