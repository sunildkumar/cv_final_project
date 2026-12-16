# Goal 2 bottle development collection at 3,300 scenes

Can the same Goal 2 rollout protocol supply enough independent development
scenes to compare streaming forecasts with a larger and more representative
validation cohort? This collection extends the [700-scene training and
30-scene validation release](bottle-continuous-cache.md). It does not fit
models or extract embeddings.

| Development split | Existing scenes | Added scenes | Total scenes | Total attempts |
| --- | ---: | ---: | ---: | ---: |
| Train | 700 | 2,300 | 3,000 | 15,000 |
| Validation | 30 | 270 | 300 | 1,500 |

All five attempts from a scene belong to the same split. Existing development
membership remains fixed. Earlier sealed assessments retain their membership;
the publisher uses prior seals only for identity and overlap checks. No
held-out footage or test scores enter the release.

## Collection protocol

The new scene IDs are 1000–3569, with independent proposal seeds
`70202000 + scene_id`. Rank these new IDs by SHA-256 of the ASCII string
`goal2-bottle-scale3-v1:goal2-scene-NNNN`. Assign the first 270 to validation
and the remaining 2,300 to training before any simulator outcomes are
observed. Assignment uses no success labels, event types or release-based
filter. Both splits use the same proposal distribution and rejection rules.
All 80 batches contain 3 or 4 validation scenes so that each active board
can contribute to both splits. Hardware assignment follows availability;
the manifest receipts preserve the actual assignment.

This is the [scale-v1 perturbation recipe](goal2-bottle-scale.md). The bottle
can move up to 4 cm independently along each tabletop axis and the bowl,
cream cheese and plate up to 2 cm. Cabinet offsets are up to 2.2 cm on each
tabletop axis and the seven arm joint offsets are up to 0.035 radians.
The sampler rejects inter-object or robot-object collisions, unstable
settlement, already-satisfied goals and joint-limit violations, with at most
100 candidates per scene. The resulting diversity is across local
placements, arm starts, policy draws and action perturbations around one
benchmark anchor. Camera, objects, policy, task and broader scene geometry
are shared. These rollouts do not measure generalization to another anchor,
task, camera or robot.

Keep the original policy and asset revisions, canonical 256 × 256 Agentview
RGB at 20 Hz, native stop at at most 300 actions, and the original
post-native continuation and outcome rules. The first two attempts are
clean with distinct policy draws. The other three share the first attempt's
draw and apply seeded Gaussian noise of 0.05, 0.12 and 0.20 to the six
pose action components. The gripper action is unchanged. Keep all five
attempts, including misses and unconfirmed outcomes.

## Admission and reproduction

Use a clean committed checkout and the shared Python 3.12 rollout runtime
from scale-v1. The launcher checks the pinned server lock, validates the
physical GPU index against its UUID, and uses the existing project and host
GPU locks and EGL device validation. The asset resolver verifies the
pinned Hugging Face dataset revision. Use one detached tmux run and a
distinct external log per board. Before launch, check live occupancy and
reconcile any previous owner's outstanding lease. Start with authorized
free boards on Floodcity and Bumbershoot1; Bumbershoot2 boards may join
after their prior work is released. Record the operation's actual source,
commands, output path and physical devices with the run.

Set `root` to one new shared directory on the server filesystem,
`source` to the exact checkout commit, and `gpu` and `uuid` to the verified
physical board identifiers. Every board first collects one qualification
scene with five attempts. The ten reserved qualification IDs are
3570–3579, ordered by Bumbershoot1 indices 0–3, Bumbershoot2 indices 0–1,
and Floodcity indices 0–3. These starts are outside development membership.

```bash
source=$(git rev-parse HEAD)
scripts/bottle-scale3-worker.sh qualify "$root" "$source" "$gpu" "$uuid"
```

Require the successful process exit, the matching finished receipt and
the sealed manifest with five attempts before production on that board.
The qualification reruns inventory, receipt hashing, full video frame and
timing checks, shared reset identity, proposal replay, raw contact ancestry,
action intervention checks and geometric outcome checks. The recorded
startup-to-audit seconds and bytes provide bounded throughput and disk
estimates. Compare the qualification recipe and tools with scale-v1.
The fixture verifies the collection path on one start per device.

```bash
scripts/bottle-scale3-worker.sh collect "$root" "$source" "$gpu" "$uuid"
```

The shared part directory creation claims each part once. Each completed
part has its own owner receipt, native collector receipt pair, manifest
and seal. A failure leaves the part and active marker for reconciliation.
Before retrying, verify the original process and child exited and the
board released, then preserve the incomplete part and active marker
outside their claim directories. Use the same source and campaign.
The queue stops after the finite part list. Worker exit alone does not
establish complete coverage.

Historical scale-v1 BS1 training collection took about 1.32–1.36 admitted
minutes per scene. At that rate the additional 2,570 scenes take roughly
56–58 GPU-hours, or about eight hours on seven equally fast boards, before
startup, audit and contention. Floodcity and the new runtime mix need
their own measured rates. Use pilot bytes and available storage to check
capacity before starting production.

## Publish and audit

After all parts seal and the devices release, use the collector checkout
or a later checkout containing the publisher. The prior raw development
plan contains exactly the legacy train and validation rows and is
pinned by SHA-256. The prior scale root supplies the archived seal
metadata and the original reference list.

```bash
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=''
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/checkouts/libero-two-gpu.2MWM1b/server/.venv"
"$HOME/.local/bin/uv" run --project server --locked --no-sync python -u \
  scripts/publish-bottle-scale3.py "$root" \
  "$HOME/cv-bottle-raw-cache/outputs/v1/plan.json" \
  "$HOME/cv-bottle-scale-data/outputs/scale-v1"
```

The publisher checks exact coverage and verifies every new video SHA-256.
It checks group IDs, proposal seeds, realized initial-state hashes and
physical reset hashes against the new parts, qualification starts and
916 prior group identities. The resulting `development-index.json`
links the full 16,500-attempt inventory and the exact new footage for
subsequent feature extraction. The legacy plan and existing feature
artifacts remain read-only.

Use the publisher's raw outcome and eligibility counts by split and action
noise, observed GPU seconds, and 5th, 50th and 95th percentiles of accepted
physical offsets to characterize the expansion. These are descriptive
checks. Validation was assigned without outcomes and measurement cannot
justify relocating an inconvenient scene. Compare legacy and new feature
coverage separately after extraction.

## Evidence

Local CPU tests verified fixed and disjoint membership, distribution of
validation across queue parts, source binding, and rejection of altered
qualification evidence. Both collection and publisher command-line
imports loaded in the locked CPU environment. No new hardware outcomes or
completed production artifacts are recorded here yet.

### Initial hardware checks

Qualification and collection pin `37409ee5735aefb25916852b60fc654c8c353fa7`.
Output root `/millcreek/home/sunil/cv-bottle-expansion/outputs/v1`.
Campaign SHA-256 `94d825508c8aca8ec6a5bcf2ab3f5a08272ca62ad0f7a5c9c078e304f59d8bcd`.
BS1 slots 0–3 and Floodcity slot 8 passed the initial five-attempt
audit. Their individual pilot payloads ranged from 9.8 to 16.3 MB.
Even the largest extrapolates to about 42 GB before embeddings,
well within the observed 3.0 TiB available. These are pilots only.

Slot 6 failed the exact paired-reset check at scene 3576, attempt 1.
Slot 7 twice and slot 9 once failed CUDA placement. The four failed
qualification directories are preserved next to v1 under failed-qual-*.
Do not use them as qualification evidence. BS1 later lost its SSH route,
and FC2 acquired other jobs. No incomplete pilot belongs in production.

### Production underway

Bumbershoot2 indices 0 and 1 passed qualification and started production at
about 20:27 UTC on December 15 in detached sessions `sc3-collect-4` and
`sc3-collect-5`. Their qualification payloads were 15.3 and 16.3 MB.
At 21:13 UTC both were completing their first parts. Additional launches
remain contingent on live admission and release. The configured BS1
SSH route returned no route to host, and FC2 was occupied. FC0, FC1 and
FC3 are excluded from production.

By 21:23 UTC both first parts passed their full collection audits. Each
contains 33 independent starts and 165 attempts.

| Host and index | Part | Attempts | Startup through audit | Payload bytes | Manifest SHA-256 |
| --- | --- | ---: | ---: | ---: | --- |
| Bumbershoot2 0 | 00 | 165 | 3,240.84 s | 478,272,567 | `bbf62475d0a819c404bd6126a5080109a8bc98aa264a5d275bb0591782873175` |
| Bumbershoot2 1 | 01 | 165 | 3,170.38 s | 458,824,895 | `75804259aa84175ae9007b56208bdd4967088e40e0eee8bec7313f718f3cf08c` |

Both workers claimed fresh parts and began their second runtime
initializations. The observed first-part pace projects about 35 hours
remaining on two continuously available boards, assuming similar runtime
and auditable output across parts. The initial payload rate projects
about 36.5 GB for the 2,570 added scenes. The shared mount reported
3.0 TiB and about 6.33 billion inodes available. Both the scale output and
the existing v1 raw cache report the same filesystem device from Floodcity.

At 22:27 UTC parts 00–03 were sealed, verifying that both Bumbershoot2
workers could reload the runtime and complete a second full part. At
22:58 UTC those workers had logged 921 attempts in total, with four
parts sealed and no failures. Bumbershoot1 still returned no route to
host. Previously qualified Floodcity GPU 2 became idle. Known preceding
compute processes were gone, live memory was 4 MiB with no compute apps,
and both official locks were available. Its pinned production worker
entered `sc3-collect-8` at 22:58:57 UTC under PID 3105252, physical UUID
`GPU-8a91270a-7895-efc2-ee25-18d4439e055e`, and the same source and
campaign. The worker recorded its owner and began model startup. The new
board's sustained production rate remains unmeasured.

Floodcity GPU 2 exited with code 1 in part 06 after the exact reset pairing
check failed on scene 1006, attempt 3. Its first three attempts had the
same raw first-frame SHA-256, the same realized state SHA-256, and
positions and velocities that matched the archived initial snapshot
byte for byte. The failing attempt was still in a temporary directory
that the collector removed when the check raised. Its mismatching field
cannot be identified from saved evidence. The failing production log has
SHA-256 `b5a83a3cdb550a8bffdb590078a54a0bcf2a0ccf084163cb246a4a8a823f9e69`.

The failed part, device marker and log are preserved at
`/millcreek/home/sunil/cv-bottle-expansion/outputs/failed-collect-8.vCXgVz`.
The wrapper and worker had exited and both official locks were available.
The recovery moved only the old claim and marker under both locks.
Other compute on FC2 was left in place. Both Bumbershoot2 workers had
already advanced beyond part 06. An eligible new worker can claim it on
entry, or a separate final queue sweep must cover it after a current
worker releases. The original part membership and exact pairing check
remain fixed. Further Floodcity rollout is paused pending review.

### Throughput check

At 00:21 UTC December 16, Bumbershoot2 had sealed eight parts (1,320
attempts) and logged 1,439 attempts. The preceding 19.55 minutes added
119 logged attempts, or approximately 6.1 attempts/minute across both
boards. For the eight sealed 165-attempt parts, observed startup was
2.98–4.43 minutes, admitted rollout was 46.04–53.42 minutes, and the
inline audit was 1.43–1.75 minutes. Startup and audit jointly occupy
about 9–11% of observed wall time.

Two short device samples showed the 24 GiB boards each using about
18.4 GiB and GPU compute utilization mostly in the low single digits.
The Python workers' main threads each used approximately 10 CPU seconds
in a 12-second interval. Host-wide CPU idle time was about 52% and I/O
wait near zero. These observations are consistent with a mostly serial
simulation, render and observation path. They do not isolate its cost
from the encoding stage. Faster uninterrupted collection depends on
additional qualified boards. Additional processes on the same boards
would exceed their measured memory capacity. The configured BS1 route
remained unavailable, and the Floodcity boards remained outside
production after their earlier failures.

At the same checkpoint, the existing BS1 name resolved on Floodcity and
Bumbershoot2. Both had an on-link route but failed to establish the known
SSH connection, and both cached a failed neighbor entry for BS1. The
configured VPN alias for Floodcity also timed out before SSH startup.
There was no verified alternate path to the qualified BS1 devices.

At 00:31 UTC, Floodcity indices 1 and 3 showed no compute processes,
4 MiB allocated and 0% GPU utilization. Both reported `GPU Recovery
Action: Reset` in the current `nvidia-smi -q` result. No recovery action
was performed. The owner also confirmed that indices 0 and 2 are
reserved for other users. No Floodcity device is available for Scale3.
