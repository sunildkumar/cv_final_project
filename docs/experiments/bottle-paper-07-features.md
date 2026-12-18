# PAPER-07 assessment enrollment and frozen visual features

## Question and method

Generate exactly the assessment windows used to compare pretrained continuous
visual monitors and Qwen on 150 newly collected simulator starts. Each start
has five attempts. Use only the released scene IDs 760–909 and the established
recovery-aware first-terminal rule with the 15 cm grasp detector. The candidate
and full evaluator freeze specify 20 Hz Agentview input, inclusive clip ends
at `15 + 10k`, 16 contiguous current frames, and an exact future clip ending
40 frames later. A preterminal window receives continue, fail or complete
if the event/horizon is known. Censored observations without the complete
horizon remain unknown. The classification roster intersects known targets
and exact future availability. The warning ledger retains all causal at-risk
observations, including unknown targets. Late clips are retained in the
continuous feature grid to support exact indexing, but excluded from risk time.

The encoder is frozen V-JEPA2 ViT-L FPC64-256 revision
`b3c1679b7c34d3255ef3547f27c7b226aefab26f`. Decode using the established
Agentview preprocessing, SDPA and BF16 autocast with batches of four padded
by repeating their last clip. Convert the output tokens to FP16 before
pooling. Compute the same 4×4 grid of cell means in FP32 and the global mean
of its sixteen cells in FP32. For the separate latest-frame control, repeat
the final RGB frame to 16 and run the same independent frozen extraction
only at matched current endpoints. No model fitting, model selection,
scaling, new operating thresholds, or paid inference occurred in H1.

## Exact reproduction

H1 ran source `5d5b3a5d667f350ae1d56e5d25a8dac4361e3fd6` with the previously
qualified development runtime under `/millcreek/home/sunil`. H1's immutable
machine plan is `cv-bottle-holdout-paper07/outputs/h1-plan.json` (SHA-256
`ac1d68d8ec8ca19cbd8c4b47835c8eab8017dac0573c25c7c390262fa080fa26`). The
coordinated freeze and release receipts are stored beside it. Freeze SHA-256
`4381011cc6e60986a0c0a50e1146c2e7749215b639509a205a8634daec35a25b`, release
SHA-256 `3bf2322295ddf53fed815d34c221af93296ab4b776ca277c35928d7c501d4bf4`.
Reproduction on a fresh authorized output directory only. The original
assessment receipt binds the one-time execution; preserve it and its results.

```bash
cd ~/cv-bottle-holdout-paper07
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-encoder-parallel-cu128"
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
run() { "$uv" run --project encoder-cu128 --locked --no-sync python -u "$@"; }
run -m cv_final_project.bottle_holdout_features development \
  ~/cv-bottle-raw-cache/outputs/v1 ~/cv-bottle-raw-events/outputs/events.json \
  ~/cv-bottle-stream-pilot/outputs/pilot
stage="$PWD/outputs/assessment-v1"
run -m cv_final_project.bottle_holdout_features enroll \
  ~/cv-bottle-scale-data/outputs/scale-v1 \
  ~/cv-bottle-raw-cache/outputs/v1/plan.json "$stage" \
  "$PWD/outputs/freeze.json" "$PWD/outputs/release.json"
source=$(git rev-parse HEAD)
grid=$(sha256sum "$stage/grid.json" | cut -d' ' -f1)
# Use independent durable sessions and the UUID locks after verifying release.
bash scripts/bottle-holdout-feature-worker.sh "$stage" "$grid" "$source" 0 GPU-e2e1e952-fb87-773e-ce18-ef4b1fe0acb6 extract 0 2
bash scripts/bottle-holdout-feature-worker.sh "$stage" "$grid" "$source" 1 GPU-78f61f97-3526-216d-f682-95adf299afe8 extract 1 2
# After both workers exit successfully, combine their immutable directories.
run -m cv_final_project.bottle_holdout_features combine "$stage" \
  "$stage/bumbershoot2-0-extract.o7JePh" "$stage/bumbershoot2-1-extract.ghivi6"
```

The lock SHA-256 is
`f6e60c32fcc744dc69b499b242f151e9c9090842bb99a846ce1f8d1944433fc7`.
Runtime PyTorch 2.11.0+cu128, Transformers 5.22.2, PyAV 15.1.0, NumPy 2.5.5.
Both RTX 4090 devices passed the bounded replay on four development clips
with maximum relative L2 error 0, minimum cosine 0.9999999999999998 and
peak allocation 1,583,724,032 bytes before release. The raw replay receipts
are in `outputs/h1-dev-qualify.F7zFBH`. The prior [repeated-frame qualification](bottle-paper-controls.md)
used these same devices and feature helpers. Development label replay
reproduced all seven archived label arrays exactly (35,404 rows), and the
19 targeted stream/role CPU tests passed. A synthetic two-shard combination
verified independent row permutations, matched repeated rows and exact
FP32 global means irrespective of worker input order.

## Assessment enrollment and support

The run verified 750 attempts from 150 scenes, the expected five attempts per
scene, producer seal and manifest digests, and video byte hashes disjoint
from the development enrollment. The fresh producer was originally stored
under its `test` collection role and restricted to 760–909; the earlier test
set was never accessed for this experiment.

| Quantity | Count |
| --- | ---: |
| Complete ordinary grid clips | 18,162 |
| At-risk causal endpoints | 7,397 |
| Matched classification windows | 7,201 |
| Continue | 4,402 |
| Fail | 1,915 |
| Complete | 884 |
| Unknown targets with missing future | 196 |
| Known targets with missing future | 0 |
| Censored trajectories | 49 |
| Terminal at or before excluded observation | 10,765 |
| Post-native observations included | 1,215 |
| Post-native observations excluded | 1,471 |

Among trajectories, the first terminal outcomes were stable upright placement
221, unrecovered miss 363, tip 98, off-target drop 11 and unstable placement
8. Forty-nine trajectories had no observed terminal and were censored at
native time limit. The exact support and exclusions by outcome/class are
recorded in `label-summary.json`.

| Stage artifact | SHA-256 |
| --- | --- |
| `plan.json` | `a263a5e7af404d43a823baa16447275623c1942ed1822df7a6a7bcb2901be230` |
| `events.json` | `b6db87046b2b4772e0e6acfd095ad02d4f973b51a529016b458cc1b97ac393f0` |
| `grid.json` | `0f2746f5c208aa906a7a6dab52b82466f45b5830bb61f4305155dd0f9e9f163a` |
| `labels.npz` | `bb2396767ec372465d70790e66469d1718e7c5d6ea904230dc6005f8d6d1b61c` |
| `roster.json` | `a5ca7474aaeb2f8b2f3de3a638a31712533aa591faf701f4a58658c46bb91e8a` |
| `label-summary.json` | `ad9f07bd7c79ab29b87f5a09406814448060db64646cba82e3897402f015d0e8` |

All paths above are in the immutable assessment stage, located at
`/millcreek/home/sunil/cv-bottle-holdout-paper07/outputs/assessment-v1`.

## GPU extraction and final verification

Both worker processes and CPU combination exited zero. GPU 0 was released
at 04:14:01 UTC and GPU 1 at 04:19:31 UTC, then returned for the downstream
scoring and Qwen jobs. Worker receipt times include loading, decoding,
extraction, pooling and output hash generation. No paid compute was used.

| BS2 worker | Attempts | Ordinary clips | Repeated clips | Elapsed s | Peak allocated bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bumbershoot2-0-extract.o7JePh` | 375 | 9,030 | 3,505 | 1,057.73 | 1,617,278,464 |
| `bumbershoot2-1-extract.ghivi6` | 375 | 9,132 | 3,696 | 1,082.23 | 1,617,278,464 |
| Total | 750 | 18,162 | 7,201 | 2,139.96 GPU-seconds | |

Worker cache receipt SHA-256 values are respectively
`4f17f4fe68c04f9e3fc759e12744455b054fcf80b31b23590a3b57595157775d`
and `ae2d9bd8e79f64179c982d165c9dd3fa96a05caa0a528e8c9ce63b1e720ca2ea`.
CPU combination verified the worker file hashes, matching grid and roster
identities, exact disjoint row membership, finite values and declared shapes,
and rejected neither shard. The final FP32 outputs and their indices are
shown below. A separate postpublication check independently compared all
7,201 roster records with the label arrays, verified each future row is
exactly four 10-frame grid steps after its current row, checked chronological
order and absence of training rows, and computed 32 sampled global means
from each feature representation with bitwise equality.

| Artifact | Shape | SHA-256 |
| --- | --- | --- |
| `pooled/index.json` | | `a584409e118198bb8d44578daa47f012af9d5f9c0d600c40e787f09ed8d4bd3f` |
| `pooled/global.npy` | 18,162 × 1,024 | `c5f2a3b525ba0e4c0689b8b8e442cbc9eda4afb8fa4f96db156c5cd906860d4d` |
| `pooled/spatial_4x4.npy` | 18,162 × 16,384 | `ea0464a1221f3c7afa6343b6ba71f8f2747778251df9ca2ace1336b9d495c28a` |
| `repeated/index.json` | | `13727064209453429356b1a0708a64e2e835b6b9fb1103efaaef5a83480336f0` |
| `repeated/global.npy` | 7,201 × 1,024 | `6af497fb73bcf2ed197a3c1177172c2849e290c56b1832fb9071f43d8a557bc2` |
| `repeated/spatial.npy` | 7,201 × 16,384 | `1b7e70bda67c8e2623550fb7f6659670404e51e434ed205a852730ec88e6165d` |

These are data and feature qualification results. They do not measure the
predictive quality of any classifier or establish generalization outside the
simulator neighborhood represented by these starts. The 196 censored-horizon
risk observations are absent only from matched-window classification, and
remain available to warning replay. Model decisions and their uncertainty
are handled by the other PAPER-07 execution tickets.
