# Failure lessons from the source campaign

These are historical observations distilled from the Oct–Nov 2026 scaling and
TruthfulQA follow-up orchestration, not live incidents or new operational grants.

| Observation | Reusable decision |
| --- | --- |
| Old ticket status rows lagged actual execution. | Read exact heads, current handoff and raw reports before scheduling. |
| Early instructions suggested an agent per GPU; the owner later preferred one lead, prep and auditor. | Follow the current ownership model; workers and agents are different resources. |
| Ready work sat behind unrelated review/pilot completion. | Release per-method gates and pipeline independent ready jobs promptly. |
| A core worktree's `.venv` disappeared and four fits failed. | Keep qualified runtimes outside disposable worktrees; inspect missing finalization before deciding to retrain. |
| Shared active environments were vulnerable to synchronization. | Freeze runtimes/source; isolate preparation and don't install into active environments. |
| A selected-state/replay check failed after fitting. | Preserve original FAIL and measured cost; link controlled proof/finalization separately. |
| Near-identical TruthfulQA baselines failed a strict guard. | Keep actual own-run values, raw flags and provenance; numerical acceptance is a separate evidence-backed decision. |
| Public W&B authentication was used for a private CoreWeave backend. | Verify endpoint/principal and use the original credential reference before diagnosing permissions. |
| Scalar/config upload approval was mistaken for broad artifact permission. | Verify what tracker logs actually contain; don't sync raw tables/prompts or weights implicitly. |
| A CLI wrapper guessed `--device-index` where the worker required `--device`. | Review the exact command and device-index semantics before launch. |
| “Validation overhead” was interpreted as hours of downtime. | Measure phases; different checkpoints are necessary work, exact duplicates may be reusable. |
| Exact duplicate scoring was optimized safely for future snapshots. | Require exact state/profile/input provenance and a full-scoring fallback; don't change active source or cadence. |
| T/F training and MC2 assessment answered different questions. | Separate objective, primary metric and aggregation; freeze a revised protocol before new selection. |
| Saved checkpoints lacked every validation state for a new primary metric. | Don't retrospectively select from biased survivors; rerun only the affected fits when authorized. |
| Native LoRA initialization was measured but transfer initialization wasn't. | Keep missing controls null; don't borrow a different measurement scope. |
| Large recurring scheduler prompts and full transcript reads inflated cost. | Small prompt → durable state; cursors and targeted evidence, quiet unchanged checks. |
| A follow-up PDF displaced the owner's expected main tables. | Update the designated main source/PDF in place and preserve the table layout. |
| An SSH jump host began shutting down, then refused connections. | Failure of all proxy aliases does not prove all GPU jobs died. Check boot/process/artifacts after recovery. |
| Reboot left queue JSON entries marked active while processes were gone. | Reconcile stale state explicitly; don't relaunch during a read-only check. |
| An app panel tool returned queued rather than opened. | Report queued honestly and provide a working file link. |

Do not import the source experiment's task list, batch sizes, package versions,
seeds, error thresholds or hardware caps into a new project by habit. Transfer
the decision process and bind new values to the target owner's approved contract.
