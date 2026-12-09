# Does changing pi0's initial flow noise produce more varied Task 3 outcomes?

## Design

This is a descriptive collection pilot. No monitor is trained or selected.
The pinned `lerobot/pi0_libero_finetuned` checkpoint is
`45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f`. Each of 60 independently
sampled scenes has five attempts. Four share a seed and scale the same
Gaussian flow draw by 0.5, 1, 1.5 or 2. The fifth keeps scale 1 but changes
the seed. The latter measures the diversity already available at nominal
scale. Only an empty action queue triggers a draw. The simulator receives
the postprocessed action unchanged. Collection stops at simulator success
or the 520-step cap (26 seconds at 20 Hz).

Each placement range has 20 scenes. Within a scene the placement is matched
across attempts. Across ranges the scenes differ, so comparisons between
ranges are descriptive. All 300 attempts belong to the pilot. Group future
splits by scene and keep these pilot scenes outside confirmatory evaluation.

## Live sampler qualification

On the separate qualification scene 40 at revision `b92a60e`, seed 1104001,
the supplied scale-one draw and the unmodified LeRobot path produced exactly
the same 520 actions, rewards, success and termination flags, timestamps,
poses and predicates. Video and both NPZ files were byte-identical. The
instrumented path drew 11 times. This checks one real trajectory on the
deployed stack. It does not establish bitwise reproducibility across hardware.

## Measurements

- A mixed scene has both successes and timeouts. A flip changes terminal
  outcome relative to the shared-seed scale-one reference.
- RMS is the root mean square difference from the reference over the first
  64 actions and six normalized arm coordinates, averaged across scenes.
  It excludes the gripper. Paired variance is the population variance over
  the four shared-seed scales, averaged over those same coordinates, steps
  and scenes. These measure command divergence, not physical distance.
- Completion quartiles condition on success. At each active 16-frame cutoff
  the clock plot reports the fraction of remaining attempts that eventually
  time out. This retrospective frequency diagnoses a potential shortcut.
- Timeout categories use simulator predicates in priority order. The bowl
  is inside at the cap, entered and later left, never entered but rose at
  least 4 cm above its initial height, or never entered and stayed below
  that lift threshold. A height change alone cannot prove a grasp.
- Each contact sheet samples six evenly spaced frames including reset and
  termination from the first matching scene and arm in deterministic order.
  The JSON records the source and times. These are illustrative examples.

## Reproduction

Start from the audited pilot on Bumbershoot or an equivalent local copy.
Run from the integrated collection checkout.

```sh
uv run --locked --with matplotlib==3.11.2 python -m cv_final_project.video.diversity_analysis outputs/pilot outputs/diversity-analysis
```

The command writes summary.json, sample sheets and diversity.png/pdf.
To verify qualification, compare `episode.mp4`, `trajectory.npz` and
`observables.npz` with `cmp` between attempts 1 and 5 under
`outputs/qualification/scene-0040`.

## Pilot outcomes at b92a60e

All 60 scenes passed the paired draw prefix and unchanged motor action checks.
Each arm has 20 attempts per placement range. Parentheses show the number
of outcome flips against the paired nominal arm. Times are the 25th, 50th
and 75th percentiles among successes, in seconds.

| Placement | Mixed /20 | 0.5 | 1 | 1.5 | 2 | Independent 1 | Completion quartiles |
|---|---:|---:|---:|---:|---:|---:|---|
| original | 14 | 16 (4) | 12 (0) | 9 (7) | 10 (8) | 19 (7) | 11.06, 11.60, 12.50 |
| moderate | 10 | 6 (4) | 6 (0) | 5 (5) | 5 (5) | 3 (5) | 11.20, 12.05, 15.10 |
| aggressive | 3 | 1 (1) | 2 (0) | 1 (1) | 0 (2) | 2 (2) | 11.24, 12.00, 12.43 |

| Placement | Paired variance | RMS 0.5 | RMS 1.5 | RMS 2 | RMS independent 1 |
|---|---:|---:|---:|---:|---:|
| original | 0.00118 | 0.03584 | 0.03255 | 0.05990 | 0.08422 |
| moderate | 0.00093 | 0.03229 | 0.02864 | 0.05292 | 0.07910 |
| aggressive | 0.00090 | 0.02867 | 0.02706 | 0.05243 | 0.07497 |

| Placement | Inside at cap | Entered then left | Lift without entry | Neither |
|---|---:|---:|---:|---:|
| original | 15 | 1 | 3 | 15 |
| moderate | 19 | 1 | 7 | 48 |
| aggressive | 9 | 5 | 11 | 69 |

## Interpretation

Across all 300 attempts, 97 succeeded and 27 of 60 scenes produced both
outcomes. Among the 203 timeouts, 43 still had the bowl inside at the cap,
7 entered then left, 21 reached the lift threshold without entering and
132 did neither. These events distinguish partial progress but do not tell
us when a failure became irreversible. For a matched visual example compare
`original-0.png`, `original-3.png` and `original-4.png`. All three start in
scene 0. Only the first finishes. Sampling six frames can miss brief events,
so categories come from the full predicate and pose traces.

Changing the seed at nominal scale produced larger mean early action
differences than changing scale in every placement group. It flipped 14/60
outcomes versus 15/60 at scale 2. The nominal arms even differ by seven
successes in the original group. With just 20 independent scenes per range
and one extra seed, there is little basis to prefer a particular scale.

The aggressive range yielded only three mixed scenes. Original and moderate
placements with independent nominal seeds look more useful for comparing
different outcomes from the same start. Elapsed time still carries strong
information. At 15.95 s the eventual timeout shares among active runs were
34/40, 75/80 and 94/94 respectively. Retain an elapsed-time control and
compare monitors at matched cutoffs. These results do not establish any
improvement in a trained monitor.

The shared Bumbershoot checkout is `~/cv-task3-diversity`. This analysis ran
there with `--sheets-only` on CPU, followed by the same `plots` function
locally with Matplotlib 3.11.2. The combined command above reproduces both.
