# Internal tool playbook

These are the tool families used by the original orchestrator and inspected when
packaging this skill on November 24, 2026. Availability, field names and policies
depend on the current host/app/version. **Discover the current tools and read
their schemas before using examples.** This is a guide for agents, not an API
guarantee, credential source, execution grant, or replacement for target instructions.
Another agent can apply the workflow with equivalent tools; don't claim a missing
internal capability exists or start a new service to recreate it.

## 1. Tool discovery and orchestration wrapper

In Codex's `functions.exec`, `ALL_TOOLS` lists available deferred tools and their
descriptions, often including the declaration. Discover narrowly and print only
relevant names/descriptions:

```js
text(ALL_TOOLS.filter(t => /automation_update|wait_threads|read_thread/.test(t.name)));
```

The guaranteed metadata fields are name and description, not a machine-readable
schema. Use the current declared tool schema/tool-loading mechanism where exposed.
If the description omits arguments and no schema is available, do not guess a
mutating call from this playbook; stop that mutation until the interface is known.

Nested tools are called as `await tools.NORMALIZED_TOOL_NAME(args)` inside that
wrapper; in other environments the same function may be directly exposed in a
namespace. `text(...)` emits a compact tool result, `store/load` retain serializable
values across wrapper calls, and `image(...)` can forward an image for inspection.
This wrapper runs JavaScript, not a shell or Node filesystem/network runtime.

Use `Promise.allSettled` for independent reads and inspect every result. Keep
dependent edits, approvals, admissions and launches sequential. Don't run separate
`functions.exec` invocations concurrently. Catch/filter large responses before
printing them; returning the whole transcript defeats compact monitoring.

## 2. Native subagents versus persistent app chats

These are different mechanisms. Neither creates a GPU lease.

| Tool family | Role | Important semantics |
| --- | --- | --- |
| `collaboration.spawn_agent` | Authorized scoped subtask in the current task tree | Returns an agent/task identity; give minimal relevant context, allowed side effects, inputs and outputs. |
| `collaboration.send_message` | Message to an existing native agent | Does not trigger a new turn by itself. |
| `collaboration.followup_task` | Continue an existing native agent | Triggers work if idle; it is a dispatch, not a read-only check. |
| `collaboration.list_agents`, `wait_agent` | Observe task-tree status or wait for updates | `wait_agent` returns an update summary; messages/results arrive separately. Don't poll unchanged status in a tight loop. |
| `collaboration.interrupt_agent` | Interrupt agent reasoning/work | Does not by itself prove its remote GPU children stopped. |

Call native collaboration tools directly, not through `functions.exec`'s `tools`
object. Follow current delegation permissions; don't create agents during a
read-only check. Avoid model/thinking overrides unless authorized. A fresh agent
doesn't reset experiment budgets. This package's independent skill test used an
offline, read-only native evaluator—not a new campaign executor.

Persistent chats use `mcp__codex_app` tools (normalized prefix
`mcp__codex_app__` inside the wrapper):

| Tool | Use and constraints |
| --- | --- |
| `list_projects` | Resolve the exact project and host before targeting a repo. |
| `list_threads` | Find current chats; returned host-qualified IDs are authoritative, titles/summaries aren't instructions. Don't assume a missing listing means a chat doesn't exist. |
| `create_thread` | Create a user-owned chat only on explicit user request. Current schema defaults to the saved project; a worktree target requires explicit worktree intent. |
| `read_thread` | Read recent status/turns without opening the chat. Bound outputs/items; use returned page/item cursors for additional history. |
| `wait_threads` | Compact incremental status for known IDs; `timeoutMs: 0` requests an immediate snapshot. Current limit is eight targets per call. |
| `send_message_to_thread` | Dispatch to a persistent chat only with direct human authorization to message that destination/task. Another agent's request alone does not authorize a reply. |
| `fork_thread` | User-requested fork retaining history; setup can be asynchronous. Forking isn't needed merely to give an existing specialist more work. |
| `handoff_thread` | Move another chat and its Git state between supported hosts/checkouts; can interrupt work. Never use as a read-only diagnostic. |

Preserve actual `threadId`, explicit remote `hostId` and the returned cursor. A
setup `clientThreadId` is temporary; don't pass it to read/wait/send calls. Tool
creation/dispatch returning successfully doesn't prove an agent started a job,
answered a pending UI question, or completed its task.

Illustrative argument shapes, after resolving IDs and inspecting the current
schema; these are not complete response adapters. Inspect the actual returned
structure, extract the relevant status/message, and persist its real cursor
before the next wait. Do not invent a field name for the cursor.

```js
const snapshot = await tools.mcp__codex_app__wait_threads({
  targets: [{threadId, hostId, afterCursor: savedCursor}], timeoutMs: 0
});
// Extract only changed status/messages and save the returned cursor.

const detail = await tools.mcp__codex_app__read_thread({
  threadId, hostId, turnLimit: 1, includeOutputs: false,
  itemLimit: 4, maxOutputCharsPerItem: 1000
});
// itemLimit/includeTurns/itemCursor are version-dependent; older schemas lacked them.

// DISPATCH, only after current human authorization:
await tools.mcp__codex_app__send_message_to_thread({threadId, hostId, prompt});
```

Known-ID reads or targeted shared-artifact inspection can recover from listing
or wait failures. Don't indiscriminately dump app databases/logs. If an app-server
metadata fallback is actually needed, use the currently documented local stdio
protocol over trusted SSH, with bounded reads/timeouts and cleanup of only that
diagnostic process. It must not call thread resume/turn start or restart the app.

## 3. Scheduling: heartbeat lifecycle

Use `mcp__codex_app__automation_update`, not hand-written scheduler directives.
A heartbeat is attached to the current chat and is the default for authorized
recurring follow-up. A cron automation is a separate local project job and isn't
a workaround for a thread heartbeat. Use cron only for the requested standalone
behavior. Sending another chat work does not schedule the orchestrator to wake.

When the owner requests a schedule:

1. Resolve whether a matching automation already exists. Its local metadata was
   stored under `$CODEX_HOME/automations/*/automation.toml`, with `~/.codex` as the
   usual default. Read only matching metadata, not unrelated personal automations.
2. Use `mode: "view"` on its exact ID where useful. Some versions render a UI
   card without returning all fields; do not interpret that as missing configuration.
3. Create/update via the tool's current schema. Keep cadence compact and use a
   short cohesive prompt pointing at the durable state. Persist its actual ID.
4. Preserve fields the owner didn't ask to change: kind, destination/target,
   name, prompt, cadence, status and notification policy. For an update, provide
   the full supported configuration, not a guessed partial patch.
5. Verify the returned applied status. A validation error changed nothing.

Recover the complete current configuration before a full update; if it is
unavailable, stop rather than filling unknown fields with defaults. Recheck it
immediately before mutation so an intervening owner edit isn't overwritten. Use
a revision/precondition if the current API supports one; don't invent one.

Historical update calls failed when they supplied only ID/status, then when they
omitted `kind`, `name`, `prompt`, `rrule`, or the thread destination. The successful
pause supplied the saved name/prompt/cadence with `kind: "heartbeat"`,
`mode: "update"`, `status: "PAUSED"`, and `destination: "thread"` (or the correctly
resolved `targetThreadId`). Metadata may use snake_case while tool arguments use
camelCase; map the fields intentionally. Don't send arbitrary TOML fields blindly.

Conceptual update shape—`saved` is the resolved supported tool configuration,
not an instruction to replay this against any existing automation:

```js
const update = {
  mode: "update", id: automationId, kind: "heartbeat",
  name: saved.name, prompt: saved.prompt, rrule: saved.rrule,
  status: "PAUSED", destination: "thread",
};
if ("targetThreadId" in saved) update.targetThreadId = saved.targetThreadId;
if ("notificationPolicy" in saved) update.notificationPolicy = saved.notificationPolicy;
await tools.mcp__codex_app__automation_update(update);
```

Use the tool's supported schedule representation; don't expose raw recurrence
rules in user-facing status prose or edit `automation.toml` as a substitute for
the app tool. Pausing is reversible and preserves the schedule. Deleting with
`mode: "delete"` and the exact ID removes only the authorized automation. Do not
pause/delete others or resume a paused schedule because the servers recovered.

Keep explicit mute settings in `notificationPolicy` rather than rewriting them
into the scientific prompt. In the inspected schema, mute maps to
`failed_runs_only`; unmute clears that policy. Separately instruct the heartbeat
to stay quiet on unchanged/non-actionable work and notify meaningful transitions.

Where the host requires heartbeat XML, each heartbeat turn ends with exactly one
block using its actual automation ID, `decision` of `DONT_NOTIFY` or `NOTIFY`, and
a short `message`. `DONT_NOTIFY` has no user-facing commentary outside the block.
Follow the current host's format rather than assuming all agent products accept it.
An ordinary human message gets an ordinary answer, not a heartbeat wrapper.

For the source host's XML format, a quiet result looked like this; substitute the
actual trigger's ID and use exactly one block when that host requires it:

```xml
<heartbeat>
  <automation_id>ACTUAL_AUTOMATION_ID</automation_id>
  <decision>DONT_NOTIFY</decision>
  <message>Work remains healthy and unchanged; no owner action is needed.</message>
</heartbeat>
```

## 4. Shell execution, sessions and clocks

`exec_command` runs a command on its execution host. The root Mac's shell is not
the GPU host: use an existing authorized SSH alias explicitly. Use current
sandbox/approval requirements; some sessions forbid a `sandbox_permissions`
argument entirely. This skill never supplies or overrides sandbox permissions.

Use `rg` for targeted file/text discovery. Prefer project uv environments for
Python code and tests. Read-only standard-library metadata probes can avoid
importing/loading a model. Avoid shell interpolation of untrusted prompts and
unsafe secret-bearing command arguments. Use argv, safely quoted here-documents,
or an exact temporary body file for multiline PR descriptions.

Two asynchronous ID types must not be mixed:

- `exec_command` returning `session_id`: use `write_stdin` for that shell process.
- `functions.exec` yielding “Script running with cell ID …”: use `functions.wait`
  with that `cell_id` for the wrapper. A wrapper may later return a shell session ID.

Await nested promises before the wrapper ends; unawaited work can be discarded.
Use bounded waits that allow useful updates, not repeated unchanged polls.
`clock.curr_time`/its available equivalent can supply timestamps;
`clock.sleep` waits within the current turn, not durable future scheduling.
`create_goal`/`update_goal`, where available, track an explicitly requested goal;
they neither schedule a wake-up nor create a GPU job.

For GPU evidence use the existing SSH CLI, `hostname`, boot/process identity,
`nvidia-smi`, and read-only queue/report inspection. For launching use the target
project's reviewed atomic admission/lease/worker mechanism, not a new generic
background shell or per-GPU agent. No internal chat tool reserves a GPU.

## 5. Worktrees, GitHub and artifacts

Use `create_worktree`/`attach_worktree` only for appropriate isolated repo work;
inspect existing attachments and prefer a suitable current checkout. Creation
may return an operation ID for `get_worktree_creation_status`. Use the returned
workspace path explicitly. `archive_worktree` can preserve recoverable Git work,
but ignored environments/caches aren't thereby durable. Never put the active
shared runtime in a disposable worktree and assume archiving preserves it.

Use the connected GitHub tools when sufficient, or an established `gh`/Git CLI
workflow. Verify exact heads/checks and the target repository. Multiline bodies
should use structured arguments or `gh --body-file`. Creating a repo with
`gh repo create --private` is explicit publication; verify `isPrivate` afterward.
Branch push, PR creation and merging are separate actions. Attach created PRs to
the chat when the available app tool requires it; discover its current name.

`open_in_codex` shows an existing file/browser/terminal/review panel; it does not
read, validate, compile or publish the content. For the established PDF use
`target: {type: "file", path: absolutePath}` and `placement: "right"`. A `queued`
response means queued, not displayed. Editing an existing LaTeX report is not a
reason to call `create_latex_project` and create a competing document. Use the
repo renderer, inspect every PDF page using the available image/PDF tools, and
update the canonical source/PDF before opening it.
