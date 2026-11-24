---
name: research-gpu-orchestration
description: Plan research projects as dependency-linked tickets and coordinate approved experiments across shared GPU servers, with immutable execution plans, evidence-based review gates, durable handoffs, failure recovery, and consolidated reporting. Use for a research campaign or an existing multi-agent GPU project; this skill does not itself grant compute, delegation, tracking, scheduling, or merge permission.
---

# Research GPU orchestration

Turn an approved research question into a finite, reviewable campaign. Keep the
research protocol, execution state, and evidence distinguishable. A prepared
launcher, a running process, a valid measurement, an audited result, and a merged
PR are different milestones.

## Start from the current contract

Read the target repository's instructions and its research context. Find the
latest owner decisions, ticket index, active handoff, exact branches/heads,
reports, and fleet configuration. Historical tickets explain intent; their old
status labels do not establish current execution state. The newest applicable
owner decision overrides an older plan; retain the superseded record.

Identify whether this request authorizes planning, read-only inspection,
implementation, execution, orchestration, or scheduled continuation. Preserve
pauses and read-only restrictions. Do not resume jobs or enable a heartbeat
because a server has recovered. Ask only for decisions that remain necessary;
do useful independent work within the approved scope.

Use the references relevant to this pass:

- Planning or decomposing work: [tickets and dependencies](references/planning.md).
- Allocating machines, launching or recovering jobs: [GPU operations](references/gpu-operations.md).
- Freezing a protocol or reviewing results: [scientific evidence](references/scientific-evidence.md).
- Coordinating agents, check-ins, and long-running work: [coordination](references/coordination.md).
- Calling Codex tools for dispatch, monitoring, schedules or execution:
  [internal tool playbook](references/tool-playbook.md).
- Timing, costs, tables, or final delivery: [reporting](references/reporting.md).
- Understanding why these rules exist: [observed failure lessons](references/lessons.md).

## Work from one durable state record

Use the existing handoff if one exists. Otherwise adapt
[campaign-state.json](assets/campaign-state.json) into a project-owned location
outside temporary storage if the campaign must survive reboots. Store actual
agent IDs with host IDs, exact source/plan/evidence references, current leases,
accepted and unresolved gates, failures, cost scope, reporting paths, and next
actions. Keep credentials out. Update it on meaningful transitions, not every
poll. Use atomic writes or one designated writer; it is not the worker-lock
database.

Do not turn a handoff into another execution framework. Keep the owner override
and actionable summary short; link to detailed immutable records. Never drop a
failure, exclusion, budget, pending question, or pause during compaction.

## Execute through explicit gates

1. Define finite deliverables and dependencies. Name an accountable owner for
   each queue, artifact interface, and independent review.
2. Freeze the scientific configuration and exact source/runtime/data identities.
   Review code and actual evidence at the agreed gate.
3. Before each launch, verify the exact host and physical GPU UUID, current
   authorization, predecessor exit/release, live occupancy, and exclusive worker
   ownership. Then use the existing launcher with a unique output directory.
4. Expand a method's queue when its own required evidence passes. Do not wait
   for unrelated methods, and do not bypass unresolved dependencies.
5. Accept results from actual completed reports and their artifacts. Keep raw
   check flags separate from an explicit scientific acceptance decision.
6. Update the established report in place, validate the artifacts, and deliver
   feature branches/PRs under the target repository's review rules.

Use [ticket.md](assets/ticket.md), [run-plan.json](assets/run-plan.json),
[fleet.json](assets/fleet.json), and [review.md](assets/review.md) as starting
points, not a requirement to create redundant documents. Example values and
unset fields are deliberately non-executable.

## Finish or pause honestly

Completion includes required fits, controls, transfer cells, verification,
uncertainty, figures, source/PDF, costs, and reviewable code—not just training
exit code zero. Report unresolved requirements prominently. Do not merge without
the applicable owner approval or infer approval from permission to execute.

On an owner pause, stop orchestration and disable the relevant follow-up. State
whether existing worker processes were left running or stopped; those are
separate actions. On a read-only check, inspect and report without dispatching
agents, starting queued work, changing leases, or resuming schedules.
