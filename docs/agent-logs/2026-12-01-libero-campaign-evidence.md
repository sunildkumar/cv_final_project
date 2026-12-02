# 2026-12-01 — LIBERO campaign evidence

[PR #41](https://github.com/sunildkumar/cv_final_project/pull/41)

## Work and tooling

The lead Codex agent coordinated the campaign and recorded owner scope and
review decisions. The GPU gate agent used Git, SSH, tmux, the locked Python
environments, and W&B to qualify the encoder and produce the checksummed cache.
The baseline agent used independent per-fit workers and audited the fixed
selection before the held-out run. The capacity and reporting agent ran the
validation-only comparisons from the exact capacity revision, verified the
durable outputs, and consolidated the Markdown reports. The evidence PR is
stacked on [PR #40](https://github.com/sunildkumar/cv_final_project/pull/40).

## Agent failures and corrections

- The preceding PR #38 environment preparation on shared NFS was canceled
  before CUDA. For #39, the gate agent verified package artifact equivalence
  and used existing read-only locked runtimes importing from the exact
  checkout.
- The original 45-minute per-shard dispatch ceiling was too short for the
  observed RTX 3090 throughput. The agent stopped the affected workers at
  complete-rollout boundaries. The stop sequence briefly left four successor
  process groups orphaned. The agent matched campaign process identities,
  stopped those groups, checked leases, preserved the exit-143 records and
  completed rollouts, and resumed with a three-hour ceiling. The CPU
  aggregator resumed after its intentional interruption marker.
- R1 raw FP32 encoder parity on RTX 3090 versus RTX 4090 failed its
  elementwise rule. The original failure remains recorded. The lead agent
  accepted the cards after an explicitly scoped downstream probability test
  on eight all-negative windows. This is a qualification limitation.
- An initial read-only held-out audit used system Python 3.10. Retrying the
  audit with the verified 3.12 interpreter passed. The official held-out job
  ran once.

## Human decisions and implementation

Sunil authorized the parallel campaign, directed the capacity work to compare
joint width and depth changes, and scoped which GPU slots could be used.
The orchestration record captures subsequent activation and stopping decisions.
This evidence consolidation has no recorded manual code or artifact review yet.

## Verification and evidence

- [Production gate and cache](../experiments/libero-production-gate-cache.md)
  records the actual four-model CUDA checks, raw parity and downstream
  comparison, 48 shard receipts, and verification of both bundle scopes.
- [Fixed baseline held-out evaluation](../experiments/libero-fixed-baseline-heldout.md)
  records the 12 frozen checkpoints and metrics independently recomputed
  from predictions on 2,708 supervised test windows. The read-only audit
  SHA-256 is
  `9ed648030745004d6e6731892303da391398f5d3c1ea47453a005807d7339c23`.
  The reporting agent verified all 12 test and 3 prior rows and all 12
  train/validation checkpoint summaries against the audited artifacts.
- [Capacity comparison](../experiments/libero-capacity-validation.md)
  records ten audited single-seed train/validation fits, independent
  qualification gates, W&B runs, release receipts, and reproduction commands.
  The reporting agent rechecked all fit identities, monitored curve hashes,
  summary AP values and online W&B IDs, and all six capacity queue exits.
- The original durable capacity report SHA-256 is
  `3eb78126bf1aaa8e518351cdb31b642b4b849e7e478c42077d82bf0528ce05db`.
  The original gate/cache report SHA-256 is
  `4c5b26501e05e6a0f9815615ac686b4fee9b8952edc428188f194fd5692767de`.
  The original held-out report SHA-256 is
  `4f3f868bdf3d567ee48f99cb6189318bc4b9322c4414d27f3e9e9d611a324bb7`.
- Local Markdown relative links and embedded shell snippet syntax passed.
- `UV_OFFLINE=1 make test PYTEST_ARGS=-q` passed 335 tests and skipped 5
  with CUDA hidden and the existing locked development environment.

## Remaining limitations

The baseline and capacity fits use one training seed. The fixed split holds out
initial-state groups within familiar tasks. The downstream raw-parity impact
probe covers eight negative windows. The capacity comparisons use validation
for both checkpoint selection and comparison. The training and inference code
is unchanged in this documentation PR.
