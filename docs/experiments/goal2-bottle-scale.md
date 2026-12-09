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

The execution revision is `cba539d138c46835e4521054a3569ffbe01ccadb`. Its
scale dispatch SHA-256 is
`a8821a9f6e25a00b1722a7a354690290c218c443b4d1000dd8887ad0391ac7e8`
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
the exact scene and attempt inventory; frozen policy/runtime and GPU
provenance; all file hashes; native-only prefix, frame count and all-intra
timestamps; labels and noise actions reconstructed from raw telemetry; five
paired first frames and realized reset states; exact proposal streams; and
absence of exact overlap with previously sealed parts and original artifacts.
The cross-shard overlap gate uses both recomputed first observed qpos, qvel
and target-frame hash and a physical reset identity covering simulator state
plus fixed body poses. Simulator time is excluded from the physical identity.
All original 200 starts, including the quarantined test, and three original
qualification starts are checked for overlap only.

## Verification and results

Collection results are pending.
