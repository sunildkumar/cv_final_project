# TNN: Concrete outcome

Type: specification / implementation / preparation / experiment / audit / synthesis
Owner: accountable person or authorized agent; queue ownership if applicable
Status: planned; implementation / experimental / audit / integration tracked separately

## Question and scope

Research or engineering question; included work; explicit exclusions. State which
owner decision authorizes this phase. A ticket alone does not authorize launches.

## Inputs and dependency gates

Exact upstream interface, branch/head, artifact and data/metric contracts. Which
CPU work can proceed now? Which evidence gates GPU work or downstream expansion?

## Deliverables and coverage

Code/artifact interfaces, fits, selected cells, distinct controls, reports/figures,
reproduction commands, evidence manifests. List expected counts and job identities.

## Frozen method and execution

Model/revision, placement, seeds, loss, masking/token normalization, LR candidate
budget and validation-only choice, initialization, effective/micro/accumulation
batches, evaluation batch, precision, validation/save cadence, selection/ties,
patience/grace/minimum gain/ceilings. Bind hardware qualification and current
resource authorization; do not assume an idle GPU is available.

## Acceptance evidence

For each required criterion: expected behavior, measurement/fixture, tolerance,
raw evidence path, independent reviewer and expansion consequence. Distinguish
machinery verification from a valid negative research result. Never label
unperformed checks PASS. Define any exact-state reuse and fallback explicitly.

## Failure/retry policy and costs

What may retry unchanged, what requires a new reviewed snapshot, and when to stop
and seek an owner decision. Preserve failures, unique outputs and cumulative
attempt costs. Specify scope of timings; no arbitrary invented resource cap.

## Delivery

Main report/source/PDF paths; feature branch/PR; required rendering/tests/audit.
Merge readiness and owner merge approval are separate from experiment completion.
