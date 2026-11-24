# Shared GPU execution and recovery

## Discover the target environment

Read project instructions and the current fleet/authorization record. Resolve SSH
aliases, actual hostnames, jump hosts, shared filesystem paths, GPU UUIDs,
qualified configurations, queue ownership, and other users' occupancy. Treat
historical resource assignments as context only. An idle device is not a grant.

Use the currently available trusted executor and routes. A host can be reachable
from the root Mac but not from another server. Don't invent an executor, copy
credentials, or repeatedly try a known-bad B2→B1 route. A shared jump-host failure
can make all aliases fail without proving all compute machines stopped.

Prefer existing queues and lease mechanisms. The skill supplies no auto-launch
script: its portable templates cannot establish authorization or atomically
coordinate a particular cluster.

If the target project has no defined atomic lease/worker-lock implementation or
post-reboot reconciliation procedure, block launches until that prerequisite is
implemented/reviewed within scope or supplied by the owner. Filling in a JSON
template is not a lease mechanism. Do not clear stale leases merely to make an
admission check pass.

## Freeze the execution bundle

Bind the reviewed plan to:

- exact source/dependency commits and a file manifest for composed sources;
- model revision, tokenizer, target placement/shapes, factor and checkpoint hashes;
- data/group membership and scorer/metric identities;
- qualified runtime lock, package versions and critical implementation hashes;
- execution profile: dtype, attention, TF32/determinism settings, checkpointing,
  max length, microbatch/accumulation/evaluation batch, and token normalization;
- physical target devices, required capacity evidence, jobs and unique outputs;
- scientific acceptance and launch-command review receipts.

Separate a plan's **canonical identity digest** from the **raw file-byte hash**.
Record the canonical serialization method (for example sorted compact JSON,
finite numbers, excluding the identity field). Verify references rather than
mixing these identities. Don't hash huge weights repeatedly when a bounded
review of accepted immutable artifact references suffices.

Executed sources and active shared runtimes are read-only. Build durable runtimes
outside disposable agent worktrees. Use the project's verified uv environment;
`uv run --no-sync --locked --project SOURCE ...` is a common frozen-execution
pattern. This flag pair alone does not prove runtime compatibility. Record and
check the environment explicitly. Never `uv sync`, install packages, change
groups, copy a changing venv, or update source under active workers.

Creating a new runtime is appropriate when qualification requires it; carrying
this campaign's exact package versions into an unrelated repo is not required.
Never run a setup/import probe that could mutate the active runtime accidentally.

## Admission before every launch

Perform admission through the existing worker/queue's atomic lock mechanism.
The checks below are one guarded action, not an invitation to race another
launcher between a read-only inventory and a later spawn.

1. Match the exact approved source, plan, command, review receipts and job scope.
2. Match actual `hostname` and physical **GPU UUID**, not index/name alone.
3. Inspect live compute processes and current occupancy. Identify whether the
   prior owner explicitly released this device. Verify its worker, wrapper, and
   child exit as relevant. A stale PID can be reused after reboot: compare host
   boot ID and process start identity, not only the numeric PID.
4. Require an explicit released lease and available exclusive worker lock. A
   failed/active lease is unresolved even if the GPU looks idle. Preserve another
   user's processes, locks, and files.
5. Verify the target device's accepted family/profile/capacity evidence. Weight
   size alone is not peak VRAM; evaluation fixtures can exercise different lengths.
6. Expose only the assigned UUID with `CUDA_VISIBLE_DEVICES`. The process then
   normally uses logical `cuda:0`; a CLI's `--device 0` may instead mean index 0
   in a plan. Read actual CLI help/code, don't guess flag names or index semantics.
7. Claim the lease atomically, launch once, persist PID/start identity, boot ID,
   command/source/plan pins and output paths, and confirm actual worker startup.

One worker per physical GPU was this campaign's owner rule. It is not one agent
per GPU. Reuse a method-aware shared queue and release slots promptly after the
complete job, including required evaluation and restoration, exits. Parallelize
ready jobs rather than creating synchronization holds between unrelated methods.

Hardware qualification is bounded and specific. Reuse existing actual evidence
only after binding model/family, runtime/scorer bytes, numerical profile,
fixtures/capacity, and required hardware identity. A new board class or excluded
physical device is not qualified by a fixture on another device. Do not rerun
qualification indefinitely; do not relabel a reused prior proof as a new run.

## Tracking without leaking or changing accounts

Treat tracking authorization and successful authentication as separate evidence.
Record the approved backend URL, entity/project, upload scope, and credential
**reference**, never credential values. Scalars/config approval does not include
raw prompts, tables containing examples, weights, or arbitrary artifact upload.

Use the original project's established env-file/secret mechanism. Check endpoint
and principal in memory before blaming permissions. A valid public W&B key can
be the wrong credential for a private CoreWeave-hosted W&B backend. Login to the
browser or a `.netrc` entry is not proof of the launch environment's configuration.
Do not dump env files, tokens, auth headers, or secret-bearing logs to the chat,
handoff, Git, command line, or external tracker. Don't hash secret files as evidence.

If a concrete write preflight is needed, keep it bounded and within the owner's
upload authorization. Do not repeat service writes or model/GPU probes once
actual compatible evidence exists. Offline mode is a separately reviewed option;
never automatically `wandb sync` a bundle whose contents exceed the upload grant.

## Failure and restart

Preserve the original report, logs, checkpoints, raw flags, leases, source pins,
cost, and stopping point. Distinguish infrastructure startup, compute interruption,
scientific verification failure, and a valid no-gain outcome.

Before retrying, inspect what actually completed. A missing environment after
training may have prevented only evaluation/finalization. A zero-update finalizer
may recover a result if the accepted selected state and missing work can be
bound exactly. It cannot fabricate an original passing replay flag.

Use exact resume only when optimizer/scheduler, Python/NumPy/CPU/CUDA RNG states,
sampler/order, committed exposure and model state can be restored under the
accepted policy. A controlled replay proof is distinct evidence from the failed
original attempt. Link them; never overwrite the failure. When equivalence is
unproved, preserve it and use the approved identical-configuration fresh-retry
policy with unique outputs; don't silently retune or change batch sizes.

If a legacy runtime reference disappeared, first verify any proposed replacement
against the accepted lock, versions and critical source hashes. An explicitly
reviewed compatibility symlink can restore a missing reference; replacing a live
different environment or mutating runtime contents to make checks pass cannot.

After a reboot/outage, read-only discovery comes first: hostname, uptime/boot ID,
actual processes, queue/report artifacts, and leases. “Active” in an old JSON
file is stale state until reconciled. Don't clear leases or relaunch on recovery
without current authorization and preserved incident evidence. Stop coordinated
launches if admission cannot be verified; make progress on unaffected local work.
