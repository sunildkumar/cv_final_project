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
Run one assigned contiguous group range per worker in tmux.

```sh
uv run --project server --locked --no-sync python -u -m cv_final_project.video.bottle_data \
  collect --gpu "$UUID" --scenes $SCENE_IDS --output outputs/production
uv run --project server --locked --no-sync python -u -m cv_final_project.video.bottle_data \
  audit --output outputs/production
```

For smoke, add `--smoke` to both commands, use groups 0 1 2 and a distinct output.
The worker commits each attempt directory atomically. The continuous `full.mp4`
is canonical external RGB encoded with fixed QP and exclusively intra frames.
Native video, transition arrays and receipt live under `native/`. The full
trajectory and simulator telemetry share the same integer frame axis at 20 Hz.
The audited JSONL manifest carries episode-relative video paths, SHA-256 digests,
labels, frame coverage, the native boundary and scene IDs. Raw artifacts and
worker receipts live on BS1/BS2 shared storage at `~/cv-bottle-data/outputs`.

## Results

Pending qualification and collection.
