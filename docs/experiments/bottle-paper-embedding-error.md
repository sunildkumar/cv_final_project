# Future embedding error versus event correctness

PAPER-04 asks whether global future embedding error and error in directions
used by a fixed linear oracle track eventual event decisions. The fixed
checkpoints and normalization are from the [fit audit](bottle-fit-audit.md)
and [oracle replay](bottle-oracle-diagnostics.md). Development-only cohort
and analysis rules were frozen in the [protocol](bottle-paper-analysis-protocol.md).
Use all 1,429 matched validation windows from 30 scenes with 849 continue,
352 fail and 228 complete targets. No new fitted model or test data.

The CPU run reproduced standardized MLP MSE for seeds 2026/2027/2028
(0.41594, 0.41319, 0.41431) and persistence MSE (1.13334). Pooled residuals
were standardized using the training normalization and projected into each
frozen F2 oracle's rank-two future subspace in its training coordinates.
Replayed F2 projections agree with the archived projected MSE. Replayed
macro-F1 values agree with archival metrics across all seeds: 78.66/79.14/78.94%
current only, 77.80/79.74/80.93% deployable forecast, 79.02/79.72/79.35% fixed
pair teacher on predicted future, and 93.24/94.36/93.70% on actual future.
Those fixed head inputs hold the readout constant when measuring rescues.
The fixed teacher is distinct from the F2 linear projection basis.

For each error axis and seed, define quartiles from error alone. The all-window
quartiles contain 358/357/357/357 windows per seed. For each bin report accuracy,
true-class minus highest competing logit, and fixed-head wrong-to-correct
rescue. Share the same 2,000 whole-scene draws with the warning and subtype
analyses. Average seed-specific statistics within every draw. The registered
analysis also compares within true class, class × two-second elapsed bands,
and class × 10-frame event-lead bands. Sparse cells have wide intervals or
undefined draws. Full support, margins and intervals by stratum are in
`errors.json`.

| Error measure used to define quartiles | Deployable accuracy Q1 / Q4 | Q4−Q1, percentage points (95% scene interval) | Deployable margin Q4−Q1, logit units (95% scene interval) | Fixed teacher rescue Q4−Q1, pp |
| --- | ---: | ---: | ---: | ---: |
| Forecast global MSE | 85.20 / 71.99% | −13.21 [−20.12, −5.87] | −2.51 [−4.21, −1.20] | +15.06 |
| Forecast projected MSE | 90.50 / 58.73% | −31.77 [−36.65, −26.71] | −3.75 [−5.00, −2.72] | +36.33 |
| Persistence global MSE | 83.05 / 77.12% | −5.93 [−13.70, 3.12] | −3.33 [−5.84, −1.19] | +10.20 |
| Persistence projected MSE | 82.77 / 65.92% | −16.85 [−24.03, −8.68] | −4.24 [−6.92, −2.05] | +20.37 |

Global forecast error separates deployable correctness across continue windows
(−16.89 points [−24.77, −8.30]) but within fail windows the estimate instead
trends positive (+10.79 [−12.66, 35.50]). Among failures in elapsed 2–4 s,
it is +0.31 [−26.99, 28.45]. Among failures at 4–6 s it is +54.27
[24.73, 75.65] across 67 windows per seed, with just 15–16 in Q1 and
20–21 in Q4. Projected error has a larger all-window accuracy gradient.
Within failures its deployable contrast is −16.68 [−34.22, 4.29]. For
the fixed teacher on predicted future it is −28.58 [−46.13, −7.53],
and actual-future rescue rises +45.46 [34.19, 55.72]. In elapsed 2–4 s
failures, the projected-error fixed-head contrast is −27.84 [−50.40, −1.52].
Across fail windows 1–10 frames from confirmation the fixed-head rescue
difference is +24.60 [4.63, 46.90]. The projected residual direction was
learned on the same task, the bins can select different windows, and the
differences are descriptive. The results support a stronger marginal
association with errors along the oracle directions, with less certain
relationships within individual outcome/time strata.

## Reproduction and evidence

Run the fixed-checkpoint command in the
[warning report](bottle-paper-warning.md#reproduction-and-evidence) at
`13e020b3204748589eafa0bd636516a487bf95ad` on Bumbershoot2 CPU with the same
locked training runtime and full development inputs. The single command
writes the per-window standardized and projected errors, logits/probabilities,
the exact row keys and scene weights to `rows.npz`, and all within-cell
summaries to `errors.json` at
`bumbershoot2:/millcreek/home/sunil/cv-bottle-paper-analysis.9X5qm7/outputs/analysis-13e020b/`.
`run.json` binds checkpoint hashes and aggregate verification metrics.
The plotting command there produces the global and projected error panel.
