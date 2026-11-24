# Scientific contracts and independent review

## Freeze roles, not just dataset names

Record fitting, selection-validation, assessment, and reserved-test membership,
group identities, overlap exclusions, prompt/label formatting, tokenizer and
truncation policy. Model-specific token counts may vary while semantic membership
stays fixed. Don't drop long examples, shorten data or use assessment to tune.
Repeatedly monitored assessment is not an untouched confirmatory test.

Specify the loss and evaluation metric separately. Check answer-only masking,
candidate normalization, primary/secondary metrics, aggregation units, direction
and ties. A training objective and a headline metric need not measure the same
thing; a mismatch needs diagnosis before declaring a method unlearnable.

The TruthfulQA follow-up illustrates this: training already used true/false
continuations, while MC2 measured a different candidate-answer behavior. The
owner approved normalized correct-label probability
`exp(logp_gold) / (exp(logp_true) + exp(logp_false))`, computed stably with log-sum-exp,
using summed continuation log-probabilities. Candidate scores were averaged within
the original question, then equally across questions. That is not classification
accuracy, token probability at an arbitrary position, or MC2.

Changing the primary metric was an explicit new protocol. Missing intermediate
validation checkpoint states meant the original trajectories could not honestly
be reselected, so nine affected fits were rerun; 63 unrelated fits remained fixed.
Saved candidate-level logits supported CPU reanalysis of unaffected transfer
sources into the revised destination. Preserve historical scores, label the
post-hoc revision, and bind every changed selection/evaluation to its new protocol.

## Verify the actual fitting state

Inspect code and durable evidence for target coverage and orientation, frozen
backbone/factors, optimizer membership, nonzero adapter updates, finite losses
and gradients, label/mask correctness, token normalization, effective batch,
ordered committed exposure and checkpoint selection. Discover parameter counts
from actual resolved targets; don't inherit another model's architecture counts.

Stopping is a contract: initialization, validation cadence, grace, significant
gain threshold, patience, CE tiebreak and update/epoch ceilings. Validate actual
arithmetic. A CE tiebreak should not reset primary-score patience unless the
protocol says so. An initialized intervention can validly win selection; label
step zero and distinguish its score from the untouched dense baseline.

Qualification/first-fit replay and every-fit checks may have different approved
coverage. Do required frozen/finite/optimizer/exposure/count/reload checks each
fit. If extra replay is omitted under an approved policy, report “not performed,”
never PASS. Don't add full replay to every job by habit.

## Baselines, transfer and reuse

Native own-run assessment and a common transfer suite can have different groups,
prompts, hardware or numerics. Bind each selected result to its own compatible
base and initialization controls. Do not substitute a common rounded baseline
for a method's actual recorded value. Unmeasured controls stay null: in this
campaign LoRA native initialization was measured, but transfer initialization
was not. Neither zero-initialized LoRA nor a short fixture proved it interchangeable
with a full-suite native dense-base forward pass.

Exact duplicate evaluation can be measured once only if equivalence is proved:
saved/in-memory/reloaded intervention state, frozen model identity/state, input
membership/order, tokenizer/scorer/profile, numerical/hardware compatibility and
evaluation mode. Record original measurement reference, state verification,
reuse decision and whether a full rescore actually occurred. Fall back to full
scoring if any required equivalence is missing. Identical scores alone are not
equivalence. Don't create a broad cross-run cache without an approved need.

An optimization of duplicate selected-reload validation does not permit reducing
validation cadence, changing checkpoint selection, using a subset, or skipping
final assessment. Never patch active executed source to apply an optimization;
review/test/audit it and freeze new snapshots for future jobs.

## Interpret checks honestly

Preserve raw strict tolerance flags. Ordinary floating-point reconstruction
roundoff can be accepted under an applicable owner policy when controlled
source-repeat, dense-vs-factorized, loss/prediction and state-integrity evidence
supports it. Keep that scientific acceptance separate from the raw FAIL. A
small mean difference alone doesn't justify waiving a check. Never round away
a baseline mismatch or raise tolerances to manufacture a pass.

Independent review should read the actual changed code and representative raw
artifacts, not merely repeat the author's summary. Require meaningful negative
tests for identity mismatches, missing roles, incompatible profiles and invalid
control reuse; a test mirroring the implementation proves little. CPU and
hardware evidence have distinct scopes. CI missing an optional GPU/PEFT dependency
may need correctly scoped tests plus explicit dependency-enabled coverage, not a
blanket skip that removes the only real verification.

Use per-gate acceptance: accepted, accepted with explicit limitations, or blocking.
Name expected/observed behavior, exact evidence and next action. Unresolved
required checks block dependent expansion/readiness even with green CI. A
scientifically valid no-gain fit is not a failure of implementation. Keep research
outcome, machinery verification and merge readiness separate.

## Paired uncertainty without duplicate analysis

Resample the correct independent unit—questions, source groups or documents—not
correlated candidate rows. Use paired selected/base/initial observations with
identical membership. Preserve each metric's agreed within-group and aggregate
weighting. Save the input manifest, group means/order, RNG method/seed, resample
indices, replicates and quantile convention once, under one author. The auditor
can reconstruct a bounded set of group means, draws and quantiles without
repeating the full bootstrap. Reuse compatible draws deliberately; don't reuse
intervals from a different metric or checkpoint.

The original follow-up used 2,000 draws, native seed 23023 and transfer seed 25;
these are historical protocol values, not universal defaults. Intervals describe
the fixed single-seed checkpoints on observed groups. Eight tasks are not eight
independent replications; don't infer a universal scaling law or causal model-size
effect from three pretrained checkpoints.
