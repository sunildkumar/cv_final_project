# Scale3 throughput diagnostic

Review the active [Scale3 collection](bottle-scale3.md) without changing
its protocol or dispatch. Identify what limits per-scene throughput and
why the Floodcity qualification rejected its reset check. Inspect the
collector, policy inference, simulator reset, and receipt requirements.

Rank changes by implementation and qualification effort, likely time
saved, and whether already running workers and sealed parts can be
retained. Evaluate safe intra-worker parallelism and batched inference
under a single device lease. Use source and recorded evidence only. No
launches, GPU tests, collection edits, or relaxed acceptance bounds.

## Findings

The first two Bumbershoot2 production parts each contained 33 scenes and
165 attempts. End-to-end rates were 96.1 and 98.2 seconds per scene, including
runtime startup and audit. The sealed receipts do not split the time among
policy inference, simulation and rendering, encoding, or audit. At these
rates one additional equally fast board would reduce the earlier two-board
remaining-time estimate from about 35 to 23 hours, assuming similar
availability and no competition for the host or shared filesystem.

### Floodcity

The archived FC1 qualification attempts `failed-qual-7-1797365895` and
`failed-qual-7-1797366170` and FC3 attempt `failed-qual-9-1797366069` failed
in LeRobot PI0 initialization at `self.model.to(config.device)` with
`cudaErrorDevicesUnavailable`. This call is downstream of the launcher’s
lease, occupancy, physical CUDA UUID, and EGL ordinal checks. It occurs before
the simulator reset and first rollout. These are context or device-availability
failures at policy placement. They provide no evidence of a reset mismatch.

On the read-only snapshot at 00:23 UTC December 16, driver 575.57.08 reported
`GPU Recovery Action: Reset` on FC1 (PCI 21:00.0) and FC3 (C2:00.0), and
`None` on FC0 and FC2. FC1 and FC3 were at 4 MiB, 0% utilization and no
compute apps. Both were in default compute mode with MIG disabled. NVML
reported no uncorrectable ECC or pending row remap on either board.
The account could not read system-wide kernel messages to confirm an Xid
or the initiating event. Device nodes existed for all four GPUs. FC0 and
FC2 had active compute and were ineligible at this snapshot.

FC1 and FC3 are the clearest potential capacity recovery. An authorized
host operator needs to clear the reported driver recovery action using the
host's procedure, then verify the recovery status and repeat the unchanged
occupancy, lease, UUID, EGL, and qualification checks. The recorded evidence
does not support an ordinal change, an idle-memory threshold change, or
another identical retry while the recovery action persists. This diagnostic
did not request a reset, acquire a device lease, or start a process on a GPU.

FC0 failed scene 3576 on attempt 1 in `failed-qual-6-1797365930` and on
attempt 2 in `failed-qual-6-1797367239`. FC2 failed scene 1006 on attempt 3
in `failed-collect-8.vCXgVz`. The shared check rejects if either the
canonical first RGB frame or the initial physical signature differs from
attempt 0. The bad attempt was removed with its temporary directory.
Passing attempts alone cannot distinguish drift in the render, physics,
or their observation order. FC2 passed its earlier single-scene
qualification, so a subsequent clean qualification alone would leave
this production failure unexplained.

The archived run directories are under
`/millcreek/home/sunil/cv-bottle-expansion/outputs` on Floodcity's shared mount.

### Minimal exact-pair diagnostic

When the two devices are separately available and approved, preserve the
existing qualification rules and run a diagnostic outside the production
root under the same host and project locks. Pin the existing rollout
source, lock, assets, board identity and snapshot digest. Use the archived
immutable scene 3576 snapshot on FC0 and scene 1006 snapshot on FC2,
with the original attempt order and seed sequence. Store the diagnostic
outputs outside the sealed collection. The diagnostic has two stages.

1. Run repeated restores in one runtime through the same hard-reset,
   snapshot restore, warm-start clearing, controller update and first
   canonical observation as production. Preserve both exact comparison
   digests per attempt before any policy action. On any mismatch save both
   raw uint8 frames, per-field numeric bytes for qpos, qvel, target position
   and target rotation, and the fixed fixture poses. Report the first
   differing indices and maximum absolute difference for localization.
2. If reset-only repetitions pass, repeat the short ordered sequence
   with full preceding rollouts and the same boundary capture. Prior
   trajectory or renderer state may matter. Label rendering-only,
   physical-only, and combined differences using byte equality.
   Capture before cleanup. Keep the production gate exact.

The first capture point is the canonical RGB built from the observation
returned by `set_init_state`. The physical signature is taken afterward
by the observer, following warm-start clearing and controller reset.
If only pixels diverge, compare pre-canonical output, canonical output,
and a diagnostic rerender at the same restored state. If the physical
fields diverge, compare restored state and target pose directly before
and after controller handling. Rerenders and tolerances are localization
tools. They do not supply substitute frames or acceptance evidence.

## Ranked throughput options

| Priority | Option | Effort and likely effect | Existing workers and seals |
| --- | --- | --- | --- |
| 1 | Restore the Bumbershoot1 route and recover FC1/3 through authorized host maintenance | No collector changes. Adds whole-board throughput if devices pass the current gate. FC1/3 recovery is actionable because the driver explicitly reports it. | Existing workers and seals can remain on the pinned campaign. Each new board still needs current admission and qualification. |
| 2 | Isolate FC0/2 reset mismatches with the exact-pair diagnostic | Small diagnostic harness. Can recover eligible board-hours if a reproducible underlying cause is corrected under review. Passing the idle check alone is insufficient. | Keep all active work. Diagnostic output stays outside production. Any reset change needs new source review before use. |
| 3 | Keep one runtime per board across part boundaries | Moderate engineering. The worker currently reloads the model, assets and simulator for every 32–33-scene part. Measure startup separately before estimating savings. Reuse may carry renderer or simulator state across parts. Require exact-output comparisons through boundaries and receipt provenance per part. | Requires a separately pinned prospective worker. Existing workers may continue as scheduled. |
| 4 | Overlap CPU video writing, verification and hashing with the next rollout | Moderate engineering. Today the GPU-owning loop waits for native and full H.264 writes, decode checks and compressed telemetry. Bound the host-only queue, keep temporary attempts isolated, preserve ordered group verification, and require CPU helpers to drain before receipt, seal or lease release. Speedup depends on measured serialization time. | Requires prospective worker qualification. Existing workers can stay on v1. |
| 5 | Run multiple simulators and batch PI0 refills within one board lease | High effort. Separate simulator processes or isolated contexts and per-episode reset, RNG, processor and action-queue state. Batch only ready refills and verify per-episode noise hashes, actions, frame bytes and simulator trajectories against the serial path. Different batched kernels can change actions and downstream outcomes. | Do not insert into the running campaign. Benchmark as a later separately pinned worker only after profiling shows a policy or rendering bottleneck. |

The active campaign requires one exact collection source in its manifest
and seal chain. A code change cannot claim production parts under that
same campaign. Existing sealed parts remain valid under the current
protocol. Any prospective source combination needs explicit acceptance and
publisher verification of disjoint membership and source provenance.

## FC2 reset-only execution gate

Freeze one diagnostic-only replay of scene 1006 on Floodcity device 2
with the archived `initial.npz`, its independently checked hash, and
the exact Scale3 rollout plan. Use the original pinned simulator runtime,
policy and assets. The replay uses the original five attempt identities
in original order, with no policy actions or simulator steps after the
restored initial observation. Record the attempt identities and preserve
every captured canonical RGB array and the exact physical fields hashed in
production, even when they differ. Externally published success means
complete evidence capture. Pair equality is a separate observed result.

Use one fresh directory outside production. Admission requires an
independently reviewed source, archived snapshot hash and exact output
path, physical FC2 UUID `GPU-8a91270a-7895-efc2-ee25-18d4439e055e`,
no active compute or pending recovery action, and the existing host and
project GPU leases and CUDA UUID/EGL checks. Do not interrupt other
work. Preserve each mismatch and continue only within the fixed five-attempt
budget. Stop
on identity drift, capture failure or lost lease. No automatic retries.
A complete reset-only mismatch localizes the affected field for review.
Five equal pairs would leave the historical full-prefix failure unresolved.
Production retry and replay with preceding policy actions require a
separate reviewed plan.

### Prepared FC2 worker

Source `886375c0dff5e496f7d0c1f65b9fe2464dc73d27`. Its production reset,
observer, simulator, policy and admission modules are byte-identical to
collection source `37409ee5735aefb25916852b60fc654c8c353fa7`.
The local focused CPU tests passed for stopping at the first frame and
detecting byte differences with numeric equality. The checked archived
snapshot, scene report, and rollout plan hashes are:

| Input | SHA-256 |
| --- | --- |
| `initial.npz` | `769558d15694e4c89de764682617be70102b97c5fff964a018ee5284b21d9c23` |
| `scene.json` | `0e409e4c08cde29073f21acaa970c500ab1bdc8fc26426d046114582c286b437` |
| Rollout plan | `5e58bae438cedfdb6d04028c93dc04e73b5a357cc91eab118f13faca815314d7` |

FC0 and FC2 are reserved for other work. Diagnostic execution is
pending explicit availability and authorization. At most one diagnostic
process may own both existing FC2 locks for these five restore attempts.
The output path is the fresh sibling
`/millcreek/home/sunil/cv-bottle-expansion/outputs/diagnostic-fc2-reset-1006-v1`.
The runner checks the archive, host, physical GPU index and UUID, driver
recovery action, both locks, and the existing CUDA/EGL admission tests.
Capture files are written before field comparisons. Each completed
comparison records the two production hashes, per-field mismatch counts,
first differing indices and maximum absolute deltas. A partial run retains
its arrays. `complete.json` records complete capture and whether each
attempt matches the historical production signatures.

Only after review and release, use this command in a detached session
from a clean checkout at the diagnostic revision:

```bash
source_id=886375c0dff5e496f7d0c1f65b9fe2464dc73d27
root="$HOME/cv-bottle-expansion/outputs"
export PYTHONPATH="$PWD/src" TORCH_COMPILE_DISABLE=1 PYTHONDONTWRITEBYTECODE=1
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/checkouts/libero-two-gpu.2MWM1b/server/.venv"
"$HOME/.local/bin/uv" run --project server --locked --no-sync python -u \
  -m cv_final_project.video.bottle_reset_diagnostic \
  "$root/failed-collect-8.vCXgVz/part-06/scene-1006" \
  "$root/diagnostic-fc2-reset-1006-v1" "$source_id"
```
