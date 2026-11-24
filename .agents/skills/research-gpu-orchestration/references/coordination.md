# Agent coordination and economical continuation

## Delegate by responsibility

Resolve the intended repo/project and execution host before assigning work. Reuse
existing authorized specialists, their isolated worktrees and queues. Avoid
duplicate agents, per-GPU agents, or model changes unless requested. An independent
auditor should own its verdict/evidence rather than co-editing the lead's executed
source. An agent does not acquire compute permission by receiving a ticket.

Use available native subagent tools for subtasks when authorized. Create a new
user-owned app chat only when the user explicitly asks for one; don't generalize
historical chat creation into permission. For an already authorized persistent
chat, record actual thread ID, host ID, title, branch/PR, dependency heads, role,
resources and last delivered cursor. A temporary setup/client ID is not a final
thread ID. Asynchronous setup is not a reason to create a duplicate.

Dispatch clear prompts with objective, inputs, exact outputs, exclusions,
scientific/resource gates, budget, and what can proceed independently. Give one
owner launch responsibility per queue/device at a time. An auditor can release
a case without imposing another heartbeat approval hold once root review and
the agreed conditions are already satisfied.

## Observe evidence, not activity indicators

Prefer compact incremental waits on known IDs/host IDs and returned cursors.
Inspect only changed status, recent relevant messages and bounded outputs. Tool
schemas change: discover current capabilities instead of sending remembered
unsupported arguments. A successful message send is dispatch evidence, not proof
of execution, approval, delivery to a pending UI question, or job completion.

If listing omits remote agents, use known IDs directly. If compact waits fail,
fall back to a bounded thread read or read-only SSH inspection of shared
artifacts. Filter output before presenting it: some APIs ignore message limits
or return a whole turn. Never print complete serialized transcripts/reasoning,
unrelated logs or secret-bearing environments just to find a status line.

The original app occasionally omitted remote threads, while known-ID reads
worked; later `wait_threads` returned disk-I/O errors. These are observations,
not permanent API guarantees. A documented, bounded read-only app-server stdio
client over trusted SSH can be a last-resort metadata diagnostic if currently
supported. Inspect the installed version/protocol first. Don't patch the app,
restart agents, expose a public listener, or resume/start turns just to discover IDs.

## Bound the coordination cost

Maintain a small handoff summary with links to immutable evidence. Keep historical
failure details in linked ledgers, not the scheduler prompt. A short heartbeat
prompt should point to this state and the current owner overrides. Large repeated
prompts, unchanged log reads, broad directory scans and transcript dumps waste
tokens without improving supervision.

Schedule follow-up only when asked. Use the app's automation tools if available;
don't invent raw directives or an unrelated cron workaround. Preserve cadence,
notification preferences and the identity of the one relevant automation.
Default to quiet on healthy unchanged/pending work. Notify meaningful results,
failure, completion, or required owner action. A heartbeat firing or performing
routine work is not itself notification-worthy.

Example prompt to adapt, not execute automatically:

> Continue the approved campaign. First read STATE_PATH for actual IDs, pins,
> leases, owner overrides, accepted evidence and next actions. Reuse existing
> specialists and reviewed ready jobs. Preserve the scientific contract and live
> device admission gates. Update the established report only on content changes.
> Stay quiet unless meaningful results, failure or owner action. At verified
> completion, deliver the handoff and disable/delete only this follow-up as agreed.

Do not restore an obsolete long prompt when updating a schedule. A paused campaign
stays paused until the owner resumes it. During an explicit pause, suspend the
applicable pending dispatch/auto-continuations through their existing supported
controls before claiming orchestration is paused; preserve their plans and state.
That does not authorize killing workers already doing compute. State whether
workers were left running. Don't disable another campaign's automation.

“Check progress, don't start anything” by itself is read-only: don't wake
specialists, start prepared queues, change leases, or alter schedules. If inspection
reveals an old continuation could still launch, report that potential. Do not
silently cancel it under a read-only grant; use an already applicable explicit
pause authorization, or obtain narrowly scoped cancellation permission if that
authorization is absent or unclear. Unreachable cancellation is a limitation to
report, not evidence that the continuation stopped.

## Handoff and blockers

Record original failures and cumulative costs across agent restarts, token-limit
resets and context compactions. An agent receiving a new budget doesn't receive
new scientific or GPU authorization. Preserve exclusions, superseded jobs,
unresolved questions, source pins and designated report paths.

For a genuine external blocker, inspect useful authorized alternatives once,
record what failed, and report a concrete impact. Do not declare running jobs
dead from a gateway failure. Avoid endless polling or repeated owner alerts.
Follow the owner's requested disposition of the particular heartbeat; don't
disable unrelated automations. Never mark incomplete science complete just to
stop an automation.
