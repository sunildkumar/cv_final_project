# Bottle failure subtype and telemetry phase breakdown

PAPER-06 uses the exact H40 matched cohort, event inventory, and frozen
standard visual checkpoints from the [fit audit](bottle-fit-audit.md).
The subtype is the earliest terminal logged by the event policy. The phase
is pre-grasp until logged grasp, grasped until logged release, and released
thereafter. These telemetry fields are retrospective analysis annotations.
Use all 1,429 matched validation windows from 150 attempts and 30 development
scenes, and all 150 attempts for warnings from the
[streaming report](bottle-paper-warning.md). Five attempts were censored.
The sole logged miss followed by a lift is kept as a recovery annotation.
The [prespecified protocol](bottle-paper-analysis-protocol.md) sets the scene
draws, fit seeds, thresholds, and strata.

| Logged failure subtype | Fail windows / attempts / scenes | Current fail recall | Forecast fail recall | Forecast minus current, pp (95% scene interval) | Fixed predicted-error to actual-correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unrecovered miss | 256 / 64 / 26 | 75.00% | 81.12% | +6.12 [2.97, 9.78] | 27.86% |
| Tip | 84 / 21 / 11 | 37.30% | 35.71% | −1.59 [−12.78, 7.69] | 46.83% |
| Off-target drop | 8 / 2 / 2 | 83.33% | 100.00% | +16.67 [0.00, 33.33] | 0% |
| Unstable placement | 4 / 1 / 1 | 0% | 0% | 0.00 [0.00, 0.00] | 0% |
| All fail | 352 / 88 / 29 | 65.34% | 69.79% | +4.45 [1.53, 7.58] | 31.44% |

Rates average seeds 2026–2028. Unrecovered miss upgrades and regressions
are 9.11% [6.22, 12.65] and 2.99% [1.33, 5.03]; tip upgrades and regressions
are 6.75% [0.83, 13.10] and 8.33% [3.03, 15.63]. Across all 352 fail
windows they are 8.62% [6.36, 11.05] and 4.17% [2.30, 6.39]. The fixed
teacher receives either predicted or actual future while holding the
current input and head constant. Both the two-attempt off-target and
one-attempt unstable-placement cells are descriptive. Only 1,754 and 1,318
out of 2,000 scene draws respectively represented these subtypes.

The subtype totals sum to 352 fail windows and 88 attempts. Per-seed current
fail calls are 231/227/232 and forecast calls 247/242/248, matching the
fit-audit recall denominators for these models on the pilot cohort. Current
misassignments to continue are 95/100/93 and to complete 26/25/27. Forecast
misassignments are 79/86/80 to continue and 26/24/24 to complete. Per-seed visual probabilities
and verified reference metrics are archived. The full phase confusion and
transition table is in `subtype.json`.

| True class and phase | Windows / attempts / scenes | Current false fail calls, seed order | Forecast false fail calls, seed order | Forecast minus current false fail, pp (95% scene interval) |
| --- | ---: | ---: | ---: | ---: |
| Continue, pre-grasp | 514 / 127 / 30 | 116 / 86 / 95 | 150 / 114 / 113 | +5.19 [2.17, 8.96] |
| Continue, grasped | 335 / 79 / 27 | 34 / 52 / 47 | 50 / 43 / 33 | −0.70 [−4.24, 2.71] |
| Complete, released | 228 / 57 / 26 | 7 / 12 / 13 | 7 / 6 / 7 | −1.75 [−3.61, −0.35] |

The three remaining non-fail phase/class combinations have no support.
More forecast false fail calls before grasp accompany the gain on
unrecovered misses. The drift on tip windows is uncertain despite a high
actual-future rescue rate. Tip, miss, off-target and unstable placement
definitions use confirmation rules and can differ from visually interpretable
onset. No manual relabeling was applied.

At the 10% validation false-alarm budget, current vs forecast timely counts
are 44/64 vs 46/64 for unrecovered misses, 3/21 vs 4/21 for tips, 2/2 vs 2/2
for off-target drops, and 0/1 vs 0/1 for unstable placement. Clock was silent.
The paired timely fractions differ +3.12 points [−4.17, 11.54] on misses
and +4.76 [0.00, 18.18] on tips, conditional on fixed selected thresholds.

## Reproduction and evidence

Run the [warning report command](bottle-paper-warning.md#reproduction-and-evidence)
at `13e020b3204748589eafa0bd636516a487bf95ad` on Bumbershoot2 CPU.
Inputs, raw checks and class/episode membership are in its `run.json` and
`rows.npz`. The complete subtype outputs and per-attempt warning associations
are `subtype.json` and `alerts.jsonl` under
`bumbershoot2:/millcreek/home/sunil/cv-bottle-paper-analysis.9X5qm7/outputs/analysis-13e020b/`.
