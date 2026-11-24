# Planning projects with tickets

## Separate the question from the machinery

Write down the research question, comparators, primary outcome, evidence needed,
and explicit exclusions before designing a queue. Exploratory ideas are not an
approved experiment plan. Preserve owner-authored/protected prose where the
target repository requires it; advise without overwriting it.

A useful progression for unfamiliar research machinery is:

1. Define model/data/artifact interfaces and pin dependencies.
2. Implement the smallest reusable mechanism.
3. Verify mathematical correctness, gradients, freezing, masking, and reload.
4. Demonstrate known-target recovery where appropriate.
5. Diagnose learning on a tiny fitting fixture.
6. Run a bounded end-to-end pilot with declared selection/stopping.
7. Run the finite approved campaign and controls.
8. Evaluate fixed selected checkpoints and synthesize results.

This is a gate ladder, not a demand to repeat old experiments. Reuse accepted
evidence when its identities and assumptions still apply. A research null can
pass; a broken optimizer or unexplained fidelity failure cannot.

## Split by ownership and interfaces

For the scaling campaign, the effective split was one campaign lead owning
shared implementation/queues, one preparation specialist owning model/factor
artifacts, and one independent auditor. Campaign and synthesis tickets could
share the same lead. This avoided duplicated infrastructure and agents per GPU.
Use different roles if another project's needs warrant it; don't fix a universal
agent count. Delegate only when currently authorized.

Separate CPU preparation from GPU execution gates. Preparation can overlap runner
work once the artifact contract is agreed. A campaign can proceed while the
previous size's final report is being written, after the relevant first-fit and
hardware gates pass. Do not mistake a dependency DAG for an all-work barrier.

Example DAG, with generic ticket IDs:

| Ticket | Owner | Inputs | Exit evidence |
| --- | --- | --- | --- |
| T01 configurable runner | lead | reviewed smaller runner | regression + artifact contract |
| T02 model preparation | prep | model revision + target interface | immutable artifacts + qualified profiles |
| T03 independent audit | reviewer | T01/T02 and actual runs | per-gate and final coverage verdicts |
| T04 size A campaign | lead | T01/T02 + T03 acceptance | native fits + transfer/control coverage |
| T05 size B campaign | lead | size B qualification + accepted end-to-end procedure | same protocol, size B evidence |
| T06 synthesis | lead | accepted cohorts | matched comparisons + figures + limitations |

## Make each ticket executable and reviewable

Include the concrete question, included/excluded work, exact upstream interfaces,
deliverables, measurable acceptance criteria, execution budget/stopping, and
which actions require a later gate. Mark whether the ticket is a specification,
implementation, experiment, review, or synthesis. “Planned” never means launched.

Track separate statuses for implementation, qualification, experimental coverage,
independent acceptance, and PR integration. Green CI does not imply scientific
completion. Creating tickets does not claim GPUs, create agents, or merge code.

Count coverage before execution. For S sizes, M methods, and T tasks:

Confirm that transfer is actually included, which sources/destinations are
approved, and which controls are measured. Native-training approval alone does
not authorize the full matrix or every possible initialization control.

- Native selected fits: S × M × T, less explicitly reused accepted fits.
- Selected transfer cells: S × M × T × T if all task sources are included.
- Baseline/initialization controls, pilots, retries, and qualification are extra
  work and cost; they are not additional selected cells.

Freeze a job table rather than communicating only totals. For each row list its
method/model/task, seed, budget, selection/stopping, prerequisites, hardware,
source pin, output path, and superseded alternatives. Give superseded launchers
an explicit “do not launch” state so idle capacity doesn't resurrect them.

## Keep tuning and scope explicit

Bound candidate counts and pilot exposure before seeing results; specify the
validation-only selection rule and whether a rate is shared per method or tuned
per task. Once a method's own candidates finish and its gate passes, pipeline its
fits without waiting for other methods. A fresh full fit must use the declared
pilot restart policy. Report all pilot cost and historical tuning inequalities.

Preserve owner-selected batches, data, objectives, seeds, model limits, validation
cadence, stopping, ranks, and numerical settings. Extra GPUs increase approved
parallelism, not scientific scope. Don't add geometry, observability, larger
models, extra seeds, kernels, or a runner framework simply because capacity is
idle. Resolve resource bottlenecks within the frozen contract; a material
scientific change requires an owner decision.

For unmerged dependencies, record the exact reviewed commits and PR bases. Use
an approved stacked branch/composed immutable snapshot where appropriate; do
not merge dependencies into main as an execution shortcut. Changes after review
invalidate only affected gates, not all independent accepted work.
