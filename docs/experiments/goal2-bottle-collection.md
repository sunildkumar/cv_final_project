# LIBERO Goal 2 bottle collection

Declared before rollout collection. The pinned `lerobot/pi0_libero_finetuned` policy revision
`45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f` receives the native Goal 2 instruction,
both native cameras and proprioception with 20 Hz relative actions.
The asset revision is `0b3ea86be5fe169d0fd036ae63d1070ec09e90f6`.
The native score is the first success predicate or stop through at most 300 actions.

## Groups and controls

Collect 200 independent simulator starts, every start from one seeded proposal stream
anchored to native index 2, which was absent from the earlier 10-start pilot.
Use seed 70202000 + group index for production. Three smoke starts use 70201000 + group
index and remain excluded. Starts share an anchor and therefore test generalization
within this simulator neighborhood. The bottle XY moves up to 4 cm per axis, the
cabinet up to 2.2 cm, and bowl, cream cheese and plate up to 2 cm each. The seven arm
joints each move up to 0.035 rad. Select the first collision-free stable proposal
within 100 candidates, with 0.2 s passive settling, joint limits and the initial
goal predicate checked. Store accepted and rejected proposals and the complete reset
snapshot including fixed fixture poses. No rollout outcomes enter scene selection.

Each start has two clean policy draws and three noisy attempts. The first clean
attempt and all noisy attempts share the policy seed equal to ten times the scene
seed. The second clean run uses the next policy seed. Independent Gaussian action
noise has SD 0.05, 0.12 or 0.20 normalized units in six arm coordinates at every
control step, with clipping to ±1 and no gripper perturbation. Noise seeds are
ten times the scene seed plus the attempt index. Keep all 1,000 attempts, including
missed grasps, native timeouts and censored releases. No model fitting here.
Report native success and release-relative outcomes by perturbation, with counts of starts.

## Endpoint and continuation

A lifted grasp needs bilateral finger contact and at least 3 cm of bottle rise
above the initial frame for three consecutive frames. Release is the first of
three consecutive contact-free frames after this confirmed grasp. Contact includes
finger descendants. The policy and RNG streams continue uninterrupted after the
native stop. If the bottle has already been released, continue through release
plus 80 frames whenever needed. With observed grasp and no release, search at
most 120 steps beyond the native stop for release confirmation. A missed lifted
grasp stops at the native boundary. No action is added to the native score.

Assess the same release at its onset plus 40 frames. The ten frames ending there
must all show native region membership, cabinet contact, no finger contact and
less than 30 degrees of world-vertical tilt. Pairwise translation and rotation
over those ten frames must be at most 1 cm and 10 degrees. Other assessable
outcomes are a confirmed three-frame 60-degree tip still tilted at assessment,
a released off-target drop, or other unstable placement, in that order.
If a lifted grasp or release cannot be established, the binary label is null.
The tipping onset and assessment tilt are also kept separately.
The forecasting analysis freezes its group split and clip eligibility independently.

## Reproduction and artifacts

Use the pinned shared Python 3.12 CUDA environment and audited UUID/EGL lease.
Set `TORCH_COMPILE_DISABLE=1`, `PYTHONPATH="$PWD/src"` and
`UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/checkouts/libero-two-gpu.2MWM1b/server/.venv"`.
Run one assigned scene shard per worker in tmux. The
[dispatch record](goal2-bottle-dispatch.json) fixes all assignments and the source
and lock identities. In raw SHA-256 order of `2026:{group_id}`, the overall group
split is 140 training, 30 validation, and 30 test groups before label filtering.
Within each split, sort scene IDs and assign them round-robin across the five
listed physical GPUs. Every worker gets 28 training, 6 validation, and 6 test
groups. Each group and its five attempts stay on a single physical GPU.

The shared Linux checkout is `/millcreek/home/sunil/cv-bottle-data`. Its frozen
collection source is `597cfc86b56a1298654a12cda6416e28255c046c`, and its
`server/uv.lock` SHA-256 is
`213c96482edd8416986a445f6a25c7fb4c19b295c3c379640057b86f7db9e8e9`.
The Linux workers used `$HOME/.local/bin/uv` 0.9.22 with the existing
`--locked --no-sync` environment. No packages were installed.
The production collection plan's logical digest is
`85f884f148ee9c2b0797ea85b3585af3dab12d48b430504309bcae12cf38ea08`.
The code computes it from Python `json.dumps(plan, sort_keys=True)`, UTF-8
encoded, excluding the `sha256` key. This is distinct from the dispatch file's
raw SHA-256 `e01da870d23e21cf6ede9fda29d4b67f3b693793ea88003eedf48ba640ecafcf`.
The launcher admits each worker under shared and host-local GPU locks, checks
the assigned physical CUDA UUID and EGL device, and writes admitted and completed
receipts in the output directory.

```sh
"$HOME/.local/bin/uv" run --project server --locked --no-sync python -u -m cv_final_project.video.bottle_data \
  collect --gpu "$UUID" --scenes $SCENE_IDS --output outputs/production
"$HOME/.local/bin/uv" run --project server --locked --no-sync python -u -m cv_final_project.video.bottle_data \
  audit --output outputs/production
```

For smoke, add `--smoke` to both commands and use separate output roots.
BS1 collected groups 0–2 in `outputs/smoke`. BS2 repeated only group 0 in
`outputs/smoke-4090`, with `--partial` added to that audit. To independently
reconstruct raw contact, labels, and per-step action perturbations from either
audited manifest, run the checker from this PR at revision
`d59d322355c8f1e7926a33bce9abaf86b49ca41e` with the pinned Python environment.

```sh
"$UV_PROJECT_ENVIRONMENT/bin/python" scripts/audit_bottle_geometry.py "$MANIFEST"
```
The worker commits each attempt directory atomically. The continuous `full.mp4`
is canonical external RGB encoded with fixed QP and exclusively intra frames.
Native video, transition arrays and receipt live under `native/`. The full
trajectory and simulator telemetry share the same integer frame axis at 20 Hz.
The audited JSONL manifest carries episode-relative video paths, SHA-256 digests,
labels, frame coverage, the native boundary and scene IDs. Raw artifacts and
worker receipts live on BS1/BS2 shared storage at `~/cv-bottle-data/outputs`.

## Smoke qualification

Both original tmux jobs continued through the laptop reboot. An earlier BS1
command failed before launch because non-interactive tmux could not find
`uv` on PATH. The failure remains at `outputs/smoke.log`, and the corrected
BS1 stdout is `outputs/smoke-retry.log`. BS2 stdout is
`outputs/smoke-4090.log`. Both successful jobs used smoke plan
`d8b0a062310b3bec3b85f477f29c49dfe84ec1a19d674ef945da1a9727e6b6c5`.

| Qualification device | Starts | Attempts | Native successes by 300 actions | Eligible releases | Stable | Tip | Other unstable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BS1 GPU 0, RTX 3090 | 3 | 15 | 7 / 15 | 7 | 3 | 3 | 1 |
| BS2 GPU 0, RTX 4090, repeated scene | 1 | 5 | 2 / 5 | 2 | 1 | 1 | 0 |

All other attempts in this smoke missed the confirmed lifted grasp. Eligibility
here is a non-null release label with release frame at least 55.
The collection audit passed all 20 receipts, hashes, videos, native prefixes,
and rebuilt labels. The separate raw geometry audit reconstructed contact
descendants, grasp/release and upright support from all 20 telemetry sequences
and exactly reproduced each stored action perturbation.
The full BS1 manifest SHA-256 is
`7079ae2f631dc413f19b55338bdf5df3cd7e8f086ebc38d5a0eb935c020f480c`.
The BS2 partial manifest SHA-256 is
`daf051f48bdd28b8e961c3db0659dbcb9527280377b4b581235cff83a3575d42`.

An independent forecasting review verified the 15 BS1 artifact receipts and
reconstructed their endpoints. It also physically remuxed prefixes of a
positive and negative release and found bit-identical decoded frames for each
of five current clip windows. This checks the storage and decode boundary, not
model forecasting accuracy.

The repeated scene is a hardware qualification, not an additional independent
start or a reproducibility claim. Its attempt 4 (arm noise SD 0.20) was
stable on RTX 3090 after release at frame 88, but tipped on RTX 4090 after
release at frame 89. Its native success occurred at frames 80 and 79,
respectively. Reset state, first RGB bytes, and overlapping recorded policy
draw hashes matched for all five repeated attempts, and the other four had
equal boundary frames and outcome statuses. The production environment
therefore does not claim bit-exact trajectory parity across CUDA hardware.
The owner accepted hardware sensitivity as a scope limitation.
The production design keeps each paired group on one device and preserves
device provenance. No qualification episode enters production or model fitting.

## Production results

All 200 independent production starts and 1,000 paired attempts completed on the five pinned GPUs.
The native score is success by the native stopping boundary (up to 300 actions), and the placement
categories are measured two seconds after a confirmed release. Counts are attempted episodes,
not independent observations when comparing perturbations. The zero-noise stratum has two draws
per start. Qualification attempts are excluded.

| Arm-noise SD (normalized) | Starts | Attempts | Native successes | Stable | Tip | Off-target drop | Other unstable | Missed grasp | Release censored | Assessment censored | Eligible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 200 | 400 | 189 | 151 | 46 | 2 | 1 | 200 | 0 | 0 | 200 |
| 0.05 | 200 | 200 | 103 | 80 | 21 | 1 | 2 | 96 | 0 | 0 | 104 |
| 0.12 | 200 | 200 | 79 | 55 | 24 | 6 | 3 | 112 | 0 | 0 | 87 |
| 0.2 | 200 | 200 | 56 | 27 | 34 | 7 | 3 | 129 | 0 | 0 | 71 |
| All | 200 | 1000 | 427 | 313 | 125 | 16 | 9 | 537 | 0 | 0 | 462 |

462 attempts met the forecast data eligibility rule. They came from 160 groups and included
313 stable and 149 non-stable labels. Both eligible label classes occurred within 68 groups,
and both native outcomes occurred within 144 groups. The scene sampler rejected 19 proposals
before collecting the 200 starts. This is an in-simulator dataset result, not policy quality on unseen placements or
accuracy from a model trained on the video.

| Host / index | Admitted (UTC) | Completed (UTC) | Minutes between receipts |
| --- | --- | --- | ---: |
| bumbershoot1 GPU 0 | 17:53:28 | 18:42:53 | 49.42 |
| bumbershoot1 GPU 1 | 17:53:25 | 18:43:52 | 50.44 |
| bumbershoot1 GPU 2 | 17:53:29 | 18:44:25 | 50.94 |
| bumbershoot1 GPU 3 | 17:53:28 | 18:44:23 | 50.92 |
| bumbershoot2 GPU 0 | 17:53:16 | 18:33:52 | 40.59 |

The sum across workers is 4.04 admitted GPU-hours on the approved shared fleet. There were no
paid service calls or production worker retries. Timings are elapsed wall minutes after runtime
admission and omit startup and offline audit. The RTX 3090 and RTX 4090 ran Linux CUDA with driver
580.178.04 and 560.35.05 respectively, Python 3.12.9, Torch 2.11.0+cu128, CUDA runtime 12.8,
LeRobot 0.7.1 at `e5be0c16be1df4ae004abb4167842a7456c4cd54`, hf-libero 0.1.5,
NumPy 2.2.6 and PyAV 15.1.0. The policy and asset revisions are given above.

The sealed audit passed complete inventory, native-prefix parity, all-intra frames/timestamps,
hashes, and outcome recomputation. The separate raw geometry audit verified every episode's
contact ancestry, label, footage, and noise perturbation. A third audit re-derived all
selected/rejected proposals from the pinned seeds, verified the exact per-board dispatch and
balanced split assignments against admitted/finished process receipts, and found 200 unique
reset hashes with no exact overlap with qualification starts. No fit, held-out classifier
score, or W&B run was produced by this collection.

The shared root is `/millcreek/home/sunil/cv-bottle-data/outputs/production`.
The sealed `manifest.jsonl` SHA-256 is `1add7bc382e4d35a5913178346004ed52ecbd209f25245aaa194c4a94978e6db`.
The audit pack is `audit-kit/` with `SHA256SUMS` and `final-audit.log`.
`acceptance.json` was written atomically only after all audits passed. Its SHA-256 is
`12b60a5b228ded2b5a6c534aa582d59747856ea4db98800227a6193267add164`. The final supplementary audit
can be replayed from the shared checkout with `"$UV_PROJECT_ENVIRONMENT/bin/python" outputs/production/audit-kit/acceptance.py`.
