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

## Reproduction

Use the shared Linux checkout or copy the collection tree with its receipt
and continuation files intact. Collection settings, simulator and policy
pins are in [the collection report](three-pilot.md). Event analysis revision
`d252e7b` uses the project's locked CPU environment. From the repository root
run the following commands.

```bash
root=~/cv-three-pilot/outputs/production
out=outputs/production
uv run --locked python -m cv_final_project.video.pilot_event_report "$root" "$out" --scenes 10 --attempts 3
uv run --locked python scripts/audit_three_events.py "$root" "$out/events.jsonl"
uv run --locked python scripts/summarize_pilot_events.py "$out"
uv run --locked python -m cv_final_project.video.pilot_event_examples "$root" "$out"
uv run --locked python -m cv_final_project.video.pilot_replay "$root" "$out"
```

Set `--font` on the final command to a local TrueType font if DejaVu Sans
is unavailable. Each annotated video displays retrospective simulator
measurements at the original 20 Hz. The gold continuation header marks
post-success frames. The duplicated boundary frame appears once.
`events.jsonl` records per-episode labels, source receipt hashes, cutoffs
and separate follow-up results. `support.csv` enumerates all horizons.
`examples/index.csv` maps prespecified strata to first-by-ID clips.
Outputs remain under `~/cv-pilot-events/outputs/production` on the shared
servers. No W&B fit, checkpoint selection or test tuning occurred.

For the archived engineering runs only, use the corresponding smoke or
parity directory, one scene and one attempt. Pass `--legacy-missing-tips`
to the report and replay commands and `--legacy-fingers` to the independent
audit. These reconstruct fingertip contacts from body pairs because the
archived flags omitted finger descendants. The original bowl smoke appeared
to release before lift. Corrected contact reconstruction removed that
artifact. Production requires exact agreement with full finger flags.

The native predicate is task-specific. Bowl checks contact, height and
horizontal proximity to the plate. Bottle checks the cabinet site and
contact. Book checks inclusion of its body origin near the bottom in a
world-aligned region, so it does not guarantee full containment. The bowl
and bottle local z axes point up at reset. Tip measures change of this
axis relative to reset. Finger contact does not imply secure grasp.

## Production results

The collection has 90 rollouts, 10 benchmark starts per task with one
clean attempt and two attempts with action noise (standard deviation
0.05). Attempts share the scene and initial policy sampling stream.
The collection report gives exact seeds and limits. There is no train/test
split in this descriptive pilot. Every native success had 40 additional
frames. No timeout received a continuation.

| Task | Native / 30 | Finger contact at native | Predicate always true through +2 s | Predicate true at +2 s | Stable released placement at +2 s |
|---|---:|---:|---:|---:|---:|
| Bowl | 21 | 20/21 | 11/21 | 20/21 | 20/21 |
| Bottle | 28 | 14/28 | 19/28 | 28/28 | 27/28 |
| Book | 17 | 17/17 | 9/17 | 11/17 | 0/17 |

Stable placement in this table ignores upright orientation. It requires
the predicate, no finger contact and the ten-sample stability test above.
A supported book may still be touching the gripper or outside the narrow
native region. Four books met target-contact rest at +2 s. Eleven still
touched fingers. Zero met stable released native placement even transiently
in the continuation. These finite observations cannot establish permanent
failure. In particular, an episode ending with fingers touching has no
observed released placement at the native boundary. Any later outcome is
structurally censored in the original recording.

| Task | Grasp / lift / release observed before or at native end | Mixed native outcomes / 10 scenes | Mixed among noisy pair / 10 | Same-cutoff disagreement scenes at 3.2 s | Positive / negative native forecast clips | Median positive lead |
|---|---:|---:|---:|---:|---:|---:|
| Bowl | 28 / 28 / 7 | 5 | 2 | 6 | 84 / 136 | 1.525 s |
| Bottle | 29 / 29 / 3 | 2 | 1 | 2 | 112 / 68 | 1.650 s |
| Book | 19 / 19 / 2 | 5 | 5 | 7 | 68 / 486 | 1.625 s |

Same-cutoff disagreement includes different timing among eventual
successes. Each native success has at least one eligible 0.8–3.2 s warning
opportunity. The clean/noisy native counts are 9/10 and 12/20 for bowl,
9/10 and 19/20 for bottle, and 6/10 and 11/20 for book. Release is often
unobserved before native termination. Bottle release has 3 observed, 14
absent by end, 12 partial runs and 1 ineligible episode. It has zero
fully observed 3.2 s negative clips after confirmed grasp. Do not train a
native-only release predictor on that support.

## Exploratory bottle timing

After seeing the native examples we examined tipping in greater detail.
The 60° threshold and three-frame persistence were fixed in the original
protocol. The upright terminal criterion and timing breakdown are
exploratory. Reproduce from revision `7fa2218` after the commands above.

```bash
uv run --locked python -m cv_final_project.video.bottle_timing "$root" "$out"
uv run --locked python scripts/bottle_pair.py "$root/bottle/scene-0003" "$out/bottle-matched-noise.mp4" --attempts 1 2
uv run --locked python scripts/bottle_pair.py "$root/bottle/scene-0000" "$out/bottle-pair.mp4"
```

The paired replays align at first native success, trim only the longer
prefix, and preserve 20 fps. The status and angle are simulator readouts.
`bottle-timing.csv` reports first crossing and confirmation separately.
For terminal upright stability, all ten final samples additionally need
target contact and tilt below 30°. Missing or insufficient future samples
do not certify a negative. A release-relative interval starts at first
finger separation sustained for three samples after confirmed grasp.

* Of 30 bottles, one tipped without a confirmed grasp or sampled finger
  contact and timed out. A second timeout never tipped but did not meet
  upright goal stability. Neither belongs in the successful-placement
  denominator.
* Of 28 native successes, seven newly crossed 60° after separation with
  no later finger contact. None first crossed while held or was already
  at 60° at separation. Three already leaned 37.65–45.37° at separation.
  This makes current tilt a necessary comparison for future experiments.
  The remaining 21 met terminal upright stability.
* The seven crossing times after separation were 0.10, 0.15, 0.20,
  0.30, 0.50, 0.55 and 1.15 s. Confirmation of separation consumes
  0.10 s, leaving a median 0.20 s and zero lead in one case. Relative
  to native success, crossings occurred 0.05–1.75 s later. All seven
  were tipped at the observed end. No claim extends beyond follow-up.
* Among successes, the 0.8 s window after separation has 6 positives,
  22 negatives and no censoring. At 1.6 s these counts are 7, 17 and 4.
  At 2 s they are 7, 6 and 15. A uniform two seconds after native success
  gives complete outcomes for all 28, but the origin differs from release.
* Restrict predictor inputs to complete native clips ending strictly
  before native termination. Six of seven post-separation tips admit at
  least 0.8 s warning within a 1.6 s horizon. All seven do within 3.2 s.
  This measures opportunity only. A real-time predictor must operate
  without knowing future success or the release time.
* Tipped successes occur in scenes 0, 3, 6 and 7. Scenes 0, 3 and 7
  contain both upright and tipped successes. Scenes 3 and 7 retain both
  outcomes among the two noisy attempts. All three attempts tip in scene
  6. With so few independent scenes, these are screening counts.

## Visibility review and recommendation

An agent inspected sampled frames in the exported contact sheets and
paired replays. The gripper is visible in the reviewed examples, but its
fingers often overlap the manipulated object. In bowl scenes 0, 1 and 5
the rim and plate remain partly visible around the gripper. Lift and gross
displacement are easier to see than exact release. In book scenes 0 and 1
the book silhouette is visible in transit. The dark caddy walls and fingers
partly or fully hide its lower edge on insertion, making the body-origin
predicate visually indeterminate. In bottle scenes 0, 2, 3 and 5 the
cabinet and bottle silhouette are visible over portions of the carry.
The gripper can hide the neck before release, and the dark cabinet reduces
contrast after tipping. The matched scene 3 replay visibly separates the
upright and sideways outcomes. A single view does not reliably reveal
contact or the exact first 60° crossing. No human visibility ratings or
population visibility estimates were collected.

For a physical forecasting study, prioritize **bottle tipping**. Record
longer follow-up beyond release, add visually varied camera views, collect
many more independent starts with repeated attempts, and hold out whole
scenes. Compare against current tilt, recent angular velocity and elapsed
time. Predefine whether the model operates on all active clips or only
at an observable placement trigger. Keep pre-grasp knocks separate. For
a simpler native predicate forecast, bowl has more mixed outcomes than
bottle and less visual ambiguity than book. No model was trained here.
