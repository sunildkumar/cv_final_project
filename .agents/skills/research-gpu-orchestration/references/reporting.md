# Timing, consolidated reports and completion

## Explain elapsed time before optimizing it

Use actual tracker history and local reports, not an estimate from model size or
GPU utilization alone. Check the correct tracking backend and whether its runtime
includes validation, loading and finalization. Reconcile clocks/restarts and
classify disjoint intervals where evidence permits:

- model/data loading and initialization;
- optimizer updates;
- scheduled validation at different checkpoints;
- checkpoint writing/reload/state checks;
- final assessment and source restoration;
- CPU preparation, queue waiting and unused allocated slots.

Do not call `job elapsed - training timer` idle GPU downtime automatically. The
remainder often contains active GPU evaluation. Nested timers overlap; don't
sum update windows that already include validation, or multiply elapsed by the
whole fleet unless measuring fleet allocation. State what remains unclassified.

For this campaign's long Hotpot run, about 221.83 minutes of validation mostly
scored different checkpoints. Removing an exact duplicate selected-reload pass
could save about 21.4 minutes plus eligible duplicate assessment, not the entire
3h42m. These historical numbers illustrate the distinction; remeasure each new
job. Reusing exact scoring is different from weakening selection cadence.

ETA should use observed remaining updates/evaluations, method/task/hardware
throughput and the actual queue dependency chain. Include expensive final scoring
and serial capacity constraints. Give a range and evidence timestamp; a faster
GPU elsewhere doesn't imply a compatible placement. Don't promise a fixed finish
time from percent training complete when evaluation dominates.

## Cost ledger

For each attempt distinguish elapsed job time, disjoint GPU-active phase time
when measured, training-only time, allocated fleet-hours, CPU-only analysis and
wall-clock makespan. Tag qualification, pilots, full fits, controls, transfer,
failed startup, interrupted work and retries separately. One successful attempt
does not erase its failed predecessors. Report units, hardware/profile and
measurement source; label estimates and missing timers.

## Maintain the owner's main artifact

Find the canonical source/PDF and current branch/PR before editing. Update the
existing document in place unless the owner asks for a new artifact. Keep full
tables visible; don't replace them with only a narrative summary or introduce a
competing follow-up PDF. Preserve unrelated work. A changed metric needs clear
labels/provenance, not another unrequested document.

Populate native score cells only from completed, verified full-fit assessment.
Never promote pilot/qualification results. Separate pending/running/interrupted,
completed-but-unaudited and accepted counts. Retain trainable parameter counts in
the corresponding method headers, own-run baselines, initialization selections,
tuning/precision/single-seed/assessment-history caveats and preserved raw failures.
Change the explicit owner-timezone snapshot only when report content changes;
avoid timestamp-only commits or unchanged notifications.

Transfer reports require actual complete coverage and matched own-scope controls.
Show absolute scores and selected-minus-base and, where measured,
selected-minus-initial deltas; preserve nulls. Specify macro task weights, diagonal
versus off-diagonal definitions, worst regressions and partial coverage. Don't
silently renormalize a partial matrix into a complete comparison. Keep secondary
scorers out of the primary macro's denominator. Use common heatmap scales when
comparing magnitudes. Near-ceiling headroom-normalized ratios can be unstable.

If asked for a general transfer score, define the task weighting, native-diagonal
handling, control subtraction and coverage rule before calculating it. Report
underlying cells and worst harm alongside a scalar. No single averaging choice
establishes robust method superiority.

Use the repository's prescribed renderer (`make latex TEX_FILE=...` in the source
project), inspect logs and visually inspect every page. An old PDF left by a failed
build is not the new output. Check tables, equations, caveats, clipping and page
breaks. Track intentional source and final PDF; keep build caches out of Git.
Push the feature branch/update its PR and accurately report whether a panel open
was queued or confirmed. Do not claim a queued tool response displayed the file.

## Definition of done

Audit coverage across approved fits, transfer/control cells, paired uncertainty,
selection/reload/restoration checks, numerical exceptions, failed attempts and
costs. Validate final tables/figures against raw evidence; preserve immutable
sources and manifests. Deliver reviewable code/results/report PRs plus a concise
handoff with exact heads, remaining limitations, reproduction entrypoints and
artifact locations. Merge is a separate owner decision under the repo's rules.
