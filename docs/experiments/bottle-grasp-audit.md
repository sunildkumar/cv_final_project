# Can repeated missed grasps define a terminal failure?

## Method

Use all 850 original Goal 2 development rollouts (700 training, 150 validation).
The frozen [development plan](bottle-dynamics-cache.md) registers the scene
assignments. The [collection](goal2-bottle-collection.md) records object and
gripper poses, aperture, contacts and commands. The simulator timeline can
continue after the native stopping rule. This audit covers all recorded frames.
It uses no assessment examples or learned labels.

Align action i to frame i + 1. For the initial detector a closing command
of at least 0.5 must coincide with either bottle contact or a gripper site
within 10 cm of the bottle center. Require fresh contact, 3 mm of aperture
decrease within four frames or a closing edge from an open gripper. Confirm
a lift on three consecutive frames of bilateral contact and at least 3 cm
of rise from the pre-attempt height. Count a miss only after three frames
without contact and with reopening or withdrawal to at least 15 cm. A lift
clears the miss count. A later lift need not lead to successful placement.

## Reproduction

On Floodcity use the environment in the [spatial pilot](bottle-cache-pilot.md).
The original audit ran at 8a4472ecf885e8f72fc701a12043622ad8e0a930. The
sensitivity extension uses 6e35d281c57976730384f0720fed5d36eec7e18e.
Run from the corresponding clean checkout with fresh output paths.

```bash
shared=(--development-plan "$dev/plan.json" --collection-root "$collection")
run -m cv_final_project.bottle_grasp_audit "${shared[@]}" --output outputs/grasp
run scripts/audit-bottle-grasp-sensitivity.py "${shared[@]}" --output outputs/sensitivity.json
```

## Initial detector

Among 447 episodes lacking a confirmed lifted grasp in the original collection,
269 showed zero detected attempts, 173 showed one, four showed two and one
showed three. All 403 episodes with a lifted grasp had a detected lift.
Eight episodes included a miss followed by a lift. The sole three-miss episode
was `goal2-scene-0003-attempt-4` (train), with confirmations at frames 52,
91 and 285. One example cannot establish whether this threshold permits recovery.

The detector produced 30 annotated clips, chosen across splits and candidate
categories with a preference for different scenes. Inspect the 10 cm labels
before adopting a rule. The set is deliberately enriched for edge cases.
No human adjudication has been recorded. All exported video lengths matched
the episode frame counts. The archive SHA-256 is
`70c1fb5bd252fe0995230a94c60b2150f3b8b9f750ce12a0e3c55bdbb20667ee`.

Stored on Millcreek under `~/cv-bottle-cache-pilot/outputs/grasp/` and
`~/cv-bottle-cache-pilot/outputs/grasp-review.zip`. The sensitivity output
is at `~/cv-bottle-cache-probes/outputs/sensitivity.json`.

## Proximity sensitivity

All 269 episodes without a detected attempt at 10 cm had a closing command
and over 2 cm aperture motion. None came within 10 cm, while 234 closed
within 15 cm. We therefore ran an exploratory sensitivity check. Each
withdrawal distance is 5 cm beyond its entrance radius, so both thresholds
change together. Each column counts episodes, including all attempts per
scene. The second column conditions on no original lifted grasp. The other
columns cover the entire development set.

| Radius | Attempt detected among 447 missed lifts | Any miss / 850 | Miss then lift / 850 | Three consecutive misses / 850 |
| --- | ---: | ---: | ---: | ---: |
| 10 cm | 178 | 186 | 8 | 1 |
| 12 cm | 270 | 291 | 20 | 2 |
| 15 cm | 412 | 448 | 34 | 6 |
| 20 cm | 440 | 482 | 36 | 9 |

No three-miss episode subsequently lifted the bottle in recorded footage.
All four settings detected a lift in 403 episodes. At 15 cm the six
three-miss cases span just four scenes, making a three-miss trigger too
sparse as the sole missed-grasp definition. At 20 cm there were 15 unresolved
attempts. A wider radius can include unrelated closures. For example,
`goal2-scene-0115-attempt-2` is marked as no attempt at 10 cm, but the
gripper came within 11.7 cm during closure. At 15 cm the candidate attempt
starts at frame 43 and ends with a miss at frame 63. Compare this case with
the recovery in `goal2-scene-0025-attempt-1` before selecting a threshold.

A first miss without a subsequent observed lift is a retrospective candidate.
End-of-recording censoring and possible recovery make it an imperfect proxy
for irreversibility. Keep episodes with no detected attempt visible in coverage
counts and leave ambiguous terminal times unassigned pending review.
