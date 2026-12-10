# LIBERO Goal 2 bottle rollout scale

This experiment increases the number of independently perturbed simulator starts
available for the frozen-video forecasting study. It repeats the
[original collection](goal2-bottle-collection.md) with the same policy, physics,
interventions, stopping rules, release label, and camera. The
[pinned original dispatch](goal2-bottle-dispatch.json) identifies the partition
of the original starts. The [new dispatch](goal2-bottle-scale-plan.json) fixes
all new starts, physical GPUs, and streamed shard sizes before collection.

| Role | Groups | Attempts | Membership |
| --- | ---: | ---: | --- |
| Original train | 140 | 700 | Original dispatch train partition |
| Added train | 560 | 2,800 | Scene IDs 200–759 |
| Fixed validation | 30 | 150 | Original dispatch validation partition |
| Fresh held-out | 150 | 750 | Scene IDs 760–909 |
| Quarantined original test | 30 | 150 | Original dispatch test partition |
| New hardware smoke | 3 | 15 | Scene IDs 910–912 |

All counts above are planned inventory before filtering and include five
attempts per scene. The forecasting eligibility rule requires a confirmed release
at frame 55 or later and a non-null two-second placement label. The original
train and added train together supply 700 paired groups. The old test and
hardware-smoke groups are excluded from fitting, validation and final scale
assessment. The fresh holdout remains reserved for evaluation after fixed
checkpoint selection and separate release authorization.

## Method and reproduction

All newly generated starts share native Goal 2 anchor index 2 and use disjoint
scene seeds `70202000 + scene_id`. Each proposal consists of physical
perturbations from the original sampler. It takes the first valid settled
proposal, stops after 100 candidates if none pass, and never reads rollout
labels when choosing starts. Two clean attempts use policy seeds
`10 * scene_seed` and `10 * scene_seed + 1`. The three noisy attempts
share the first clean policy seed and use independent arm-action noise SDs
0.05, 0.12 and 0.20 with per-attempt RNG seeds `10 * scene_seed + attempt`.
The native attempt stops at success or native termination by 300 actions.
Post-native continuation follows the original release-relative rules. All
completed attempts are retained regardless of outcome. The group is the
independent unit within this neighborhood of the simulator.

The execution revision is `e6c3ca3a77a8b73d985bdc427e8f3ba0975dbd88`. Its
scale dispatch SHA-256 is
`e5053460758804af155ae1145cc0b79f68237825f35fa935c2ca248c394e579a`
(raw file bytes). The Linux environment and `server/uv.lock` match the
original collection, using Python 3.12, the pinned CUDA/LeRobot environment,
and `uv run --locked --no-sync`. The runtime looks up the pinned model and
asset revisions using Hugging Face Hub. There is no fitting, W&B run, paid
service call, or package installation in rollout collection.
The dedicated shared Linux checkout and output root are
`/millcreek/home/sunil/cv-bottle-scale-data` and its `outputs/scale-v1`.

Each physical GPU processes an ordered, round-robin slice of each split.
Five workers collect train in parts of 14 groups. Three BS1 workers collect
the held-out split in parts of 14, 14, 14 and eight groups. Each of the two
BS2 physical boards and BS1 GPU 0 gets a separate hardware smoke start. The
owner moved training worker 3 to BS2 GPU 1 before production so BS1 GPU 3
could cache frozen visual features. This preserved every training and test
group ID and increased the RTX 4090 share among new training starts to 40%.
The fresh held-out starts are collected on the RTX 3090 boards.
A CPU-only sealer follows each worker's atomically committed attempts and starts
an audit after the final attempt from every assigned group in a part is present.
Run these in separate durable tmux sessions from the pinned checkout after
checking the prior worker receipt, idle GPU, and shared plus local GPU locks.

```sh
root="$PWD/outputs/scale-v1"
source_revision=$(git rev-parse HEAD)
scripts/bottle-scale-worker.sh collect "$split" "$worker" "$root" "$source_revision"
scripts/bottle-scale-worker.sh seal "$split" "$worker" "$root" "$source_revision"
```

Each part lives at `SPLIT/worker-N/part-NN/` and has a manifest with unmodified
original row schema and paths relative to that manifest. A part may reach a
consumer only after atomic publication of `seal.json`, whose
`manifest_sha256` matches the manifest's raw digest. Each part audit checks
the exact scene and attempt inventory, frozen policy and runtime, GPU
provenance, file hashes, native-only prefix, frame count, and all-intra
timestamps. It reconstructs labels and noise actions from raw telemetry,
checks identical first frames and realized reset states across the five
attempts, and verifies the seeded proposal streams. The sealer also checks
for exact overlap with previously sealed parts and original artifacts.
The cross-shard overlap gate uses both recomputed first observed qpos, qvel
and target-frame hash and a physical reset identity covering simulator state
plus fixed body poses. Simulator time is excluded from the physical identity.
All original 200 starts, including the quarantined test, and three original
qualification starts are checked for overlap only.

## Verification and results

The first two hardware smokes replayed the original protocol at revision
`63b6b1c09849daa85cbabdc11f4297ff9aa304ff` under the original dispatch
SHA-256 `a8821a9f6e25a00b1722a7a354690290c218c443b4d1000dd8887ad0391ac7e8`.
Their first launch stopped before runtime admission because the agent forced
Hugging Face offline mode. The retry restored the original pinned lookup.
See `failed-smoke-offline/` for the failed commands and logs.

| Smoke board | Scene | Attempts | Native success by 300 actions | Eligible stable releases | Admitted seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| BS1 GPU 0 RTX 3090 | 910 | 5 | 3 | 3 | 69.89 |
| BS2 GPU 0 RTX 4090 | 911 | 5 | 1 | 1 | 71.50 |

The remaining six smoke attempts missed the lifted grasp. The independent raw
geometry audit reproduced all ten labels and action perturbations. Reset
verification reconstructed 203 distinct reference starts from the original
manifests and compared the smoke's realized resets against them. The paired
audit summary is `audit-kit/smoke-paired.json` (SHA-256
`3747c694e55dc9e6225a981c3b36ee7cab099960025aa01816c27c17cc105a2b`).
The sealer additionally replayed scene 910 at the production source in
`audit-kit/hardlink-fixture/`. All five videos resolved inside the manifest
root, referred to the original file content, and preserved the original
manifest hash.

BS2 GPU 1 completed the same checks at the production revision on scene 912
after the cache diagnostic released both leases. All five attempts reached
the native limit without a confirmed lifted grasp. The earlier BS2 GPU 0
smoke exercised a confirmed release on the same GPU family. The BS2 GPU 1
smoke manifest SHA-256 is
`6ebfe754651dd7f1eee83e26ff738e41f53c16ca9da1fe756c7ccef2a1747b43`.
All five training workers have started. They use logical rollout plan
`8f2a2b5b87a5ab8a47a72da616c50b6aeb8deb343ec0a60648160dfe8da76188`.
The first production seal at `train/worker-4/part-00/` covers 14 new starts
and 70 attempts. It verified 29 native successes and 31 eligible releases
with 20 stable and 11 non-stable labels. Its manifest SHA-256 is
`a54443cac5ae990a213a63c3a77d6d5be843b5f116087e637096eb7066ed9867`.
The cache worker admitted that exact seal and independently reproduced the
31-episode eligibility count. Fresh held-out evaluation remains reserved for the fixed models.

The original-role audit verified exact memberships and attempts against both
the pinned original manifest and dispatch. The original train contributes
321 eligible episodes (218 stable, 103 non-stable) and fixed validation
contributes 81 (57 stable, 24 non-stable). The original test inventory is
quarantined. See `audit-kit/original-roles.json` (SHA-256
`044a16fc38f9e34229a936c29513cda4a8d37aa56c15c98ce0dff0b02a2e10a7`).

### Completed training collection

All 560 added training starts and 2,800 attempts completed in 40 sealed
parts by 00:17:47 UTC on December 10. The audit rebuilt all labels and
checked all attempts, including null outcomes. Native success is measured
at the original stop of at most 300 actions. Stable placement is assessed
at two seconds after the same confirmed release.

| Added training inventory and outcomes | Count |
| --- | ---: |
| Starts before eligibility filtering | 560 |
| Attempts | 2,800 |
| Native successes | 1,109 |
| Stable upright | 855 |
| Tip | 310 |
| Off-target drop | 42 |
| Other unstable placement | 10 |
| Missed lifted grasp | 1,583 |
| Forecast-eligible attempts | 1,214 |
| Forecast-eligible stable/non-stable | 855 / 359 |
| Starts with any eligible attempt | 406 |

The 700 training starts jointly provide 1,535 eligible attempts, including
1,073 stable and 462 non-stable. The 81 eligible validation attempts remain
fixed. No rollout losses, classifier accuracy, or held-out model metrics
were measured in collection.

Training collection consumed 11.493 admitted GPU-hours.
The admission-to-completion totals in minutes by physical board were 151.77,
147.44 and 150.11 on BS1 GPU 0, 1 and 2, and 121.73 and 118.55 on BS2 GPU 1
and 0. The minutes omit startup and offline shard audits. The 40 manifested
shards and ten process receipts are pinned in `audit-kit/train-summary.json`
with SHA-256 `bf5c169d64a89fbe7ce1087c1c8d17ce22f1f87e8b935854b7cf6e8cc6079842`.
The exact reset separation across original, smoke and new training groups is
recorded in `audit-kit/train-separation.json`.

The first freed BS1 board, GPU 1, was reassigned for a bounded training-cache
job after the rollout worker exited. BS1 GPUs 0 and 2 started fresh held-out
collection at 00:18:28 UTC. GPU 1 retains its original held-out scene
assignment. The cache job returned the board at 00:35:55 UTC. GPU 1 started
its held-out collector at 00:37:05 UTC with the original scene membership.

### Completed fresh held-out collection

All 150 fresh held-out starts and 750 attempts passed the artifact and label
audits across 12 sealed parts. The three worker receipt pairs matched the
frozen source, assigned GPU UUIDs and exact scene membership. All workers
exited successfully. The last worker finished at 01:47:34 UTC on December 10,
and collectors used a total of 3.235 admitted GPU-hours. The final audit
records inventory and provenance. Held-out model scoring remains reserved.

The count-only `audit-kit/test-summary.json` has SHA-256
`c12a7cc416171a7ddc9e764503b85ec39e45c5851a09b0121e85554d30a981fe`.
The independent final overlap replay verified 916 distinct group IDs, scene
seeds, realized initial-state hashes and physical reset fingerprints across
203 original references, three scale smokes, 560 added training groups and
150 fresh held-out groups. The replay receipt
`audit-kit/final-separation.json` has SHA-256
`02e003778fd740669c3521ddf6d375225cfaca2cf0498487b2615f9e71ca498d`.
Release receipts are `audit-kit/release-test-worker-0.json` through
`audit-kit/release-test-worker-2.json`. The release check confirmed the
collector processes and tmux sessions had exited and both locks were free
on each assigned GPU before handoff.

Replay the split inventory and receipt checks with the pinned source and
shared Python runtime. The test summary reports counts without test scores.

```sh
"$UV_PROJECT_ENVIRONMENT/bin/python" scripts/summarize_bottle_scale.py \
  "$PWD/outputs/scale-v1" docs/experiments/goal2-bottle-scale-plan.json \
  test e6c3ca3a77a8b73d985bdc427e8f3ba0975dbd88
```
