# Three-task pilot event protocol

## Question

Which task yields visible, temporally localized, repeatable events with
different outcomes from the same starting scene and enough video before
each event for causal forecasting? This pilot screens data. It fits no
model. Count episodes first, then scenes. Keep tasks separate. Include
every production attempt and exclude engineering smoke runs.

## Frozen endpoints

Frame zero is settled reset. Times use the recorded 20 Hz clock. Report
the first frame of each qualifying run and the confirmation frame
separately. A forecast may end strictly before onset only. The confirmation
frames define retrospective labels and cannot enter model inputs.

* Grasp proxy requires simultaneous left and right finger contact with the
  object for three consecutive samples. Report single-sided and transient
  contacts separately. Contact alone does not demonstrate control.
* Lift requires the object origin at least 3 cm above reset for three
  samples. Report whether a grasp occurred by lift confirmation. Preserve
  ungrasped lifts such as launches.
* Release requires three consecutive samples with neither finger touching
  after a confirmed grasp. Contact loss also includes accidental drops.
  Count subsequent re-grasps. Do not force all episodes into one sequence.
* Native success is the first simulator-positive sample without smoothing.
  Report the task placement predicate separately and retain its exact
  semantics. A released placement requires the placement predicate and
  no finger contact. Count target contact independently.
* Settled placement requires ten consecutive released placement samples.
  Over those ten samples the maximum pairwise world translation must be
  at most 1 cm and the maximum relative rotation at most 10 degrees.
  Record the first qualifying window, whether the terminal window qualifies,
  and any subsequent placement loss separately. This is observed stability
  over 0.45 seconds. Early termination limits this endpoint.
* Bowl and bottle tipping require at least 60 degrees of tilt from the
  initial upright axis for three samples. Report recovery below 30 degrees
  for three later samples and tip timing relative to placement. Confirm the
  body axis from geometry before interpreting tilt. Books may deliberately
  rotate, so report orientation change separately without a tipping label.
* A partial qualifying run at the boundary is right censored. Settlement
  without enough follow-through after a released placement is censored.
  Release without prior grasp is ineligible. Otherwise absent events mean
  never observed by the recorded end, with transient candidates identified
  separately. Missing or inconsistent evidence is ambiguous or an audit
  failure. Do not infer irreversible failure from a timeout. A negative
  fixed-horizon label requires observation through the entire horizon.

## Support and review

For each event, count episodes with at least one complete 16-frame clip
ending at frame 15 + 16k, strictly before onset and within 0.8, 1.6 and
3.2 seconds of onset. Also count opportunities with at least 0.8 seconds
of advance warning within each window and fully observed negative clips.
Report lead distributions, episode and scene denominators, and mixed
scenes containing both observed positives and eligible negatives.
Separate scenes with differing native outcomes, event occurrence, and
timing. Repeated attempts and overlapping targets are dependent.

Review representative first-by-ID examples in outcome strata including
censored and discordant cases. Inspect the last eligible input, onset and
confirmation plus surrounding video. Record whether the object, gripper
and target are visible, partly occluded, hidden or indeterminate, and
whether a viewer could distinguish the event. This is a purposive visual
audit, not a population estimate. Preserve simulator labels and flag
disagreements. Prefer endpoints with defensible visual evidence, both
classes across several scenes, and usable lead support. Report limitations
instead of selecting on a downstream model score.

## Design clarification before pilot inspection

The collector stops at first native success. Each task has exactly one
goal predicate. Consequently native placement and native success will
coincide, and ten frames of native placement cannot be observed on such
episodes. Treat this as structural censoring. A held terminal placement
does not establish a released stable placement. Report a separate physical
proxy using the same ten-frame stability rule with object–target contact
and neither finger touching, independent of the native predicate. This
can count leaning against the cabinet or caddy. Also report any stable
rest after confirmed release using target or other non-robot support,
regardless of location. Neither proxy certifies correct placement.

For release and recovery, restrict cutoffs to already confirmed grasp and
tip respectively. Exclude negatives whose horizon intersects an unresolved
terminal onset candidate. Report same-scene, same-cutoff disagreement among
eligible attempts, which controls elapsed time as well as initial layout.

## Conditional continuation endpoint, declared before production

For native successes with a same-policy continuation, analyze the next
40 samples separately. Verify the shared terminal state, drop the duplicate
frame and keep original labels and clip support unchanged. Count native
predicate retention at +2 s, uninterrupted retention, loss then return,
terminal finger contact, target contact, terminal ten-sample stable released
placement, and any tipping through follow-up. Report these conditional on
native success, with missing follow-up explicitly counted. Continuing the
policy changes the evaluation protocol. These outcomes cannot establish
how a stopped robot would behave. No follow-up frame is a predictor input.
