# Does the forecast horizon change who gets evaluated?

## Independent protocol

Use the [frozen sweep](task3-horizons.md) on both collections. Read the video manifest and model-only labels directly. Reconstruct every cutoff and target without importing training code. The horizon h is measured in frames at 20 Hz. For each complete observation ending at t = 15, 31, … strictly before terminal, the persistent label is one if a timed breakdown has occurred by t+h. A successful rollout stays negative. Retain post-onset observations in overall AP. For pre-onset AP, keep successes and strictly pre-onset observations. At zero horizon that subset has no positives.

Compare three supports without retraining or changing thresholds.

* **Observed** requires t+h at or before terminal.
* **Fixed** additionally requires t+96 at or before terminal. This is the exact intersection across all six horizons. It still selects on future survival.
* **Active** keeps every nonterminal observation, carrying the last state forward beyond terminal. This assumes persistence after the recording and restores many successful negatives. It is a sensitivity check. Clock scores retain the observed training lookup, with 0.5 at unseen times.

At these aligned offsets every recorded positive-horizon target is a complete clip endpoint. An aligned terminal clip can be an auxiliary target. A partial tail supplies no embedding. Terminal frames never enter the observed history as a cutoff. The active sensitivity adds no training targets. Classification uses the causal stream, with the residual prediction head supervised separately during fitting. This does not rule out compression artifacts, scene shortcuts or correlations between elapsed time and dropout.

## Support before fitting

All split and class counts are in [original](horizon-support/original.csv) and [moderate](horizon-support/moderate.csv). Test counts below show positive / eligible windows.

| Horizon (s) | Original overall | Original pre-onset | Moderate overall | Moderate pre-onset |
|---:|---:|---:|---:|---:|
| 0 | 1062/2910 | 0/1848 | 2266/3822 | 0/1556 |
| 0.8 | 1061/2774 | 45/1758 | 2266/3683 | 98/1515 |
| 1.6 | 1060/2628 | 90/1658 | 2265/3541 | 195/1471 |
| 2.4 | 1058/2482 | 134/1558 | 2264/3399 | 292/1427 |
| 3.2 | 1056/2336 | 178/1458 | 2263/3257 | 389/1383 |
| 4.8 | 1043/2044 | 257/1258 | 2246/2973 | 568/1295 |

Successful windows drop from 1,438 to 848 in original and 686 to 425 in moderate. Overall positive prevalence therefore rises substantially even though absolute positive counts fall slightly. A higher pooled AP alone cannot establish earlier visual warning. At long elapsed times merely remaining active can identify a timeout.

## Alert interpretation

Use the first threshold crossing, with each threshold frozen on observed validation at no more than 5% successful-rollout alarms. Lead is unrounded annotation time minus observation time. For each minimum lead L in 0.8 s increments, early_L counts first alerts at least L frames early, including those earlier than the horizon. timely_L additionally requires lead at most h. eligible_L counts failures with any eligible cutoff inside that interval, whether or not an alert fires. Divide timely_L by **all** timed failures for primary warning recall, retaining missed and impossible cases. Successful false-alarm rate is the fraction of successes with any crossing. Thresholds need not satisfy the validation constraint on test or under changed support. Windows and attempts within a scene are dependent.

## Reproduction

On Bumbershoot with the frozen campaigns complete, run the following from this checkout. Omit --runs and its argument to compute support without results. Plot selection uses the highest observed validation AP separately for each collection and horizon, breaking exact ties by name. Keep the same model across supports.

```sh
runs=~/cv-task3-horizons/outputs
uv run --locked python scripts/horizon_sensitivity.py ~/cv-task3-cache/outputs/production/vjepa/manifest.jsonl ~/cv-task3-pilot/outputs/gemini326/labels.jsonl outputs/audit/original --runs "$runs/original"
uv run --locked python scripts/horizon_sensitivity.py ~/cv-task3-moderate-cache/outputs/production/vjepa/manifest.jsonl ~/cv-task3-moderate/outputs/annotations/labels.jsonl outputs/audit/moderate --runs "$runs/moderate"
uv run --no-project --with matplotlib==3.11.2 python scripts/plot_horizon_sensitivity.py outputs/audit/{original,moderate,plots}
```

## Video timing and compression

All 2,000 trajectory timestamp arrays equal frame index / 20 exactly. On the decoded observations, streaming evaluation matches processing one clip at a time in the CPU model tests. Full recordings were nevertheless encoded with lossy H.264. In packet order, a later display frame precedes completion of the observed prefix at 9,325/13,348 train, 1,876/2,823 validation and 2,027/2,910 test active cutoffs in original. Moderate counts are 12,144/17,824, 2,683/3,907 and 2,654/3,822. This permits codec lookahead. It does not establish that any model exploits it or bound its effect. For strict online equivalence, retain raw frames or independently lossless observations. Reproduce with scripts/horizon_codec.py, passing the same manifest and labels followed by the production video directory.

For window-level sensitivity, hits_L / windows_L measures above-threshold recall on positive pre-onset observations whose actual lead in frames falls in (L−16,L]. Empty bins have undefined recall. This credits repeated warnings, unlike first-alert recall. All lead suffixes in exported CSVs are frame counts.

## Independent results

All 112 frozen selections from a19cc6c passed the independent audit. The raw exports are under ~/cv-task3-horizons/outputs on Bumbershoot. See the primary report for training and W&B references. Full selected test counts, lead bins, eligibility and denominators are in [original](horizon-support/original-selected.csv) and [moderate](horizon-support/moderate-selected.csv). Results are exploratory, single seed 2026, on previously examined test scenes.

At 3.2 s the validation winners were the original residual RNN and moderate residual GRU. At 4.8 s they were the original residual Transformer and moderate residual GRU. Each row below uses the same checkpoint and threshold across support rules. Triples are observed / fixed / active.

| Collection | Horizon | Overall AP | Pre-onset AP | Successful rollouts with any alarm |
|---|---:|---|---|---|
| Original | 3.2 s | .966 / .964 / .961 | .483 / .517 / .373 | 3 / 3 / 13 of 100 |
| Moderate | 3.2 s | .970 / .967 / .972 | .530 / .556 / .447 | 7 / 6 / 19 of 44 |
| Original | 4.8 s | .953 / .953 / .938 | .557 / .557 / .378 | 4 / 4 / 41 of 100 |
| Moderate | 4.8 s | .971 / .971 / .971 | .666 / .666 / .530 | 7 / 7 / 22 of 44 |

**Censoring hides operational false alarms.** A live monitor cannot know in advance that success will truncate its forecast horizon. Counting every active decision on successes reveals alarms close to completion. That comparison requires no extrapolated failure labels. The thresholds were calibrated on censored validation support. A future operational comparison should recalibrate every model on all active validation successes and use fresh held-out scenes.

At 3.2 s, the first alert was timely for 17/46 original and 46/98 moderate timed failures. Requiring at least 0.8 s of useful lead reduces these to 8/46 and 22/98. At 4.8 s the corresponding at-least-0.8 s counts are 13/46 and 48/98. An alert earlier than its forecast horizon receives no credit. The wider interval itself allows more alerts to qualify.

At 3.2 s the observed positive-window hits, ordered from nearest to farthest 0.8 s lead bin, were 23/45, 14/45, 10/44 and 8/44 in original and 60/98, 36/97, 28/97 and 24/97 in moderate. This decline illustrates why pooled state ranking alone overstates the evidence for advance warning.

For exact overlap, keep the primary scores and use replay only for newly included windows. Across validation and test the largest replay score change was 0.00000239 and the largest pooled AP change was 0.001015. Replacing every static score by its episode's first score changed pooled AP by at most 0.001469 across supports. Neither check changed any threshold crossing. The plotting command produces support.png, warnings.png and alarms.png.
