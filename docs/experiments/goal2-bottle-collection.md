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
uv run --project server --locked --no-sync python -u -m cv_final_project.video.bottle_data \
  collect --gpu "$UUID" --scenes $SCENE_IDS --output outputs/production
uv run --project server --locked --no-sync python -u -m cv_final_project.video.bottle_data \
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

Five workers were dispatched at 17:49:47–48 UTC on December 9, 2026 after
qualification and independent review. The reviewed dispatch record is also
stored next to the outputs at `outputs/production/dispatch.json`.
Admission, collection, and final production audits are reported separately.
Production measurements are pending.
