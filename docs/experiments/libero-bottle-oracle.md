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

The collection study accepted 1,000 attempts from 200 independently generated starts. Its audited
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
[Collection PR](https://github.com/sunildkumar/cv_final_project/pull/72).

Both encodes ran on `bumbershoot2` from `~/cv-bottle-oracle` at
`f370d37be360e3de82867212cdbba2f1b8b2a389`. The successful fit and score
used `~/cv-bottle-oracle-fitting` at
`90ac4652892413a235e4dfe9621424fed53aa42f`. The encoder files and lockfiles
were byte-identical across those revisions. The run artifacts are at
`/millcreek/home/sunil/cv-bottle-oracle/outputs/production-f370d37.JWsvHZ`.
Use the repository's locked training and encoder runtimes. The encoder
used uv 0.11.17 and encoder lock SHA-256
`f6e60c32fcc744dc69b499b242f151e9c9090842bb99a846ce1f8d1944433fc7`.
The GPU wrappers verify the physical device and both lock conventions.
The CPU wrapper uses the project W&B team `cv-final-project`. Environment
paths and the exact stage order are in `outputs/RECOVERY.md` on the host.

## Reproduction

The raw manifests, output checksums, clips, fitted states, W&B logs and held-out
predictions are available in the recorded server directories. From the two
pinned checkouts on `bumbershoot2`, use a fresh run directory and preserve the
role gates and physical GPU lease checks. The commands reuse the frozen data
and dataset verification scripts on the server.

```bash
cd ~/cv-bottle-oracle
encoder="$PWD"
producer=/millcreek/home/sunil/cv-bottle-data/outputs/production
stage=$(mktemp -d "$encoder/outputs/oracle-reproduction.XXXXXX")
head=f370d37be360e3de82867212cdbba2f1b8b2a389
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
export BOTTLE_ORACLE_FIT_ROOT="$HOME/cv-bottle-oracle-fitting"
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$encoder/src" \
  UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-encoder-parallel-cu128" \
  "$uv" run --project encoder-cu128 --locked --no-sync python \
  outputs/production_freeze.py "$producer/manifest.jsonl" \
  outputs/goal2-bottle-dispatch.json "$stage/plan.json"
mkdir "$stage/development"
bash outputs/gpu_stage.sh development "$stage/plan.json" "$producer" \
  "$stage/development" "$head"
test ! -e "$stage/test/cache"
bash outputs/cpu_stage.sh fit "$stage/plan.json" "$stage/development/cache" \
  "$stage/fitted-retry1" --wandb online
mkdir "$stage/test"
audit() (
  cd "$BOTTLE_ORACLE_FIT_ROOT"
  export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
  export UV_PROJECT_ENVIRONMENT="$HOME/cv-task3-horizons/training/.venv"
  "$uv" run --project training --locked --no-sync python "$encoder/outputs/audit_selection.py" \
    "$stage/plan.json" "$stage/development/cache" "$stage/fitted-retry1/selection.json" \
    "$stage/test/selection-freeze.sha256" "$@"
)
audit
bash outputs/gpu_stage.sh test "$stage/plan.json" "$producer" "$stage/test" "$head"
sha256sum -c "$stage/test/selection-freeze.sha256"
bash outputs/cpu_stage.sh test "$stage/plan.json" "$stage/development/cache" \
  "$stage/test/cache" "$stage/fitted-retry1/selection.json" "$stage/scored" --wandb online
audit "$stage/scored" "$stage/test/cache"
uv run --no-project --python 3.12 --with matplotlib==3.10.7 python \
  scripts/plot-bottle-oracle.py "$stage/scored/results.json" "$stage/scored/bottle-oracle-results"
```

## Fitting and selection evidence

The development encode produced `[402, 2, 5, 1024]` float32 features with
SHA-256 `e83e5639505d42f63a79ebde9a8ce186ecda9ded2250d9bd3f90f4211f886903`.
The first fit stopped after logging the first arm and lead because the
installed W&B client uses `Run.url`. It left no saved checkpoint or selection.
The fresh retry used NumPy 2.5.5 and W&B 0.31.2 and completed all 45 candidate
fits at the same settings. [Incomplete W&B run](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/fweq17qq).

An independent audit recomputed train-only scaling, all 15 validation
scores, and the selected update, L2 and decision threshold for every
arm and lead. It verified the 45 loss histories and hashed all fitted
states and histories before the held-out cache was created. The SHA-256
of `fitted-retry1/selection.json` is
`1464781106cc424ce33353324f0ccf8e00c651328209949913a67956c73057d5` and the
SHA-256 of `test/selection-freeze.sha256` is
`aed5c3a12b668aa492631b45287a1b437c7253084b7282df96063b0940f9a551`.
All arms had 2,049 trainable parameters and centered training rank 320 at
all leads. The current-only head at 2.0 s selected the zero-initialized
state. [W&B curves](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle).

| Arm at 0.8 s | Selected L2 | Updates | Validation balanced accuracy | Validation loss curve |
| --- | ---: | ---: | ---: | --- |
| Current only | 1.0 | 63 | 62.7% | [W&B](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/w8nmkn2p) |
| Current + actual future | 0.1 | 42 | 85.0% | [W&B](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/og35r78p) |
| Actual future only | 0.1 | 33 | 89.7% | [W&B](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/qeseaoga) |


## Held-out results

At the prespecified 0.8 s cutoff, adding actual future frames increased
balanced accuracy from **59.2% to 84.3%**. The paired gain was
**25.1 percentage points** (95% scene-bootstrap interval **+9.1 to +40.9**).
Average precision rose from 77.2% to 95.8%, a paired gain of 18.5 points
(95% interval +4.6 to +27.5). The actual-future-only diagnostic reached
84.3% balanced accuracy and 94.8% average precision at this cutoff.
[Held-out W&B run](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/og5yzltf).

| Split | Assigned scenes | Eligible scenes | Eligible attempts | Positive | Negative | Unobserved release | Incomplete clip intersection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 140 | 109 | 321 | 218 | 103 | 378 | 1 |
| Validation | 30 | 27 | 81 | 57 | 24 | 69 | 0 |
| Test | 30 | 24 | 60 | 38 | 22 | 90 | 0 |

The test no-information baselines were 50.0% balanced accuracy and 63.3%
average precision. Scores and gains below use the same 60 test attempts
from 24 scenes. Gains are in percentage points. Brackets show 95% scene
bootstrap intervals. All 2,000 draws contained both labels.

### Balanced accuracy

| Lead before release | Current only | Current + actual future | Actual future only | Paired oracle gain (pp) |
| ---: | ---: | ---: | ---: | ---: |
| 0.2 s | 64.2% [52.1, 76.9] | 90.2% [81.7, 96.8] | 83.6% [71.6, 93.9] | +26.0 [+8.3, +41.2] |
| 0.4 s | 63.4% [48.7, 76.5] | 82.3% [72.9, 90.8] | 82.4% [74.7, 93.0] | +18.9 [+3.4, +35.3] |
| 0.8 s | 59.2% [45.4, 72.1] | 84.3% [74.3, 94.0] | 84.3% [74.3, 96.5] | +25.1 [+9.1, +40.9] |
| 1.6 s | 55.5% [44.1, 67.9] | 63.9% [49.8, 76.8] | 69.4% [55.7, 81.6] | +8.4 [-4.3, +19.9] |
| 2.0 s | 50.0% [50.0, 50.0] | 65.4% [52.2, 78.6] | 57.1% [45.4, 69.5] | +15.4 [+2.2, +28.6] |

### Average precision

| Lead before release | Current only | Current + actual future | Actual future only | Paired oracle gain (pp) |
| ---: | ---: | ---: | ---: | ---: |
| 0.2 s | 76.9% [65.6, 90.7] | 97.6% [94.7, 99.6] | 96.2% [90.1, 99.4] | +20.7 [+7.3, +31.5] |
| 0.4 s | 82.1% [69.3, 93.0] | 93.1% [85.1, 99.5] | 89.9% [80.9, 99.2] | +11.0 [+0.9, +22.6] |
| 0.8 s | 77.2% [67.9, 90.6] | 95.8% [89.4, 99.7] | 94.8% [86.8, 99.9] | +18.5 [+4.6, +27.5] |
| 1.6 s | 74.8% [64.3, 89.0] | 79.8% [65.5, 92.1] | 84.0% [74.5, 94.8] | +5.0 [-8.4, +16.3] |
| 2.0 s | 63.3% [48.6, 77.4] | 78.5% [62.8, 91.7] | 72.8% [58.5, 88.2] | +15.1 [+4.3, +27.4] |

### Audit and artifacts

The held-out cache had shape `[60, 2, 5, 1024]` and payload SHA-256
`313a8372718394da5075f928bc3c0f449453d81510ae6b6e400ef07d8b74a85a`.
Both GPU leases were released after each encode. The fixed test score
completed after reading back all sealed checkpoint hashes. The independent
audit checked test/cache ancestry, zero development/test clip fingerprint
overlap, the held-out membership, and logits reconstructed from every
sealed checkpoint. It independently recalculated all point metrics, the
paired differences and confidence intervals, checked the full resample
indices, and recomputed metrics for 16 sampled draws.

In the recorded run directory, `scored/results.json` has SHA-256
`57876162f7e4815ba31fd37d00a6020322fe00e360bc8864c9231e85645de222`.
`scored/predictions-and-bootstrap.npz` has SHA-256
`1bb1a191e211b1bb891b9e5a0a082d3b6987371d57de61d0020fa9fed980a38b`.
`scored/independent-audit.log`, `scored/bottle-oracle-results.png`,
`scored/bottle-oracle-results.pdf` and the figure checksums are in the
same directory. The PNG and rendered vector PDF were inspected.

### Limits

Eligibility conditions the result on a measured release with enough history.
Only 462 of 1,000 attempts qualify, including 60 of 150 designated test
attempts. The 0.2 s and 0.4 s oracle clips overlap the endpoint's stability
window. The primary lead uses actual post-release frames that end before
that window. The matched design equalizes parameter count and nominal
regularization, and the duplicated baseline slots change the penalty on
an effective single-vector coefficient.

At 1.6 s the paired intervals crossed zero for both metrics. The other lead
estimates are secondary and use pointwise intervals. This single-fit protocol measures
sampling variation for fixed heads on these simulated scenes. Its scope
is one task, one data collection and observed actual future video.
