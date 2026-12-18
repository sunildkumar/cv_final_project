# PAPER-07 — Held-out continuous bottle assessment

## Question and predeclared test

This assessment tests whether forecasting improves three-class, two-second
event classification over an inference-capacity-matched spatial direct model.
All model weights, train normalizers, operating points, preprocessing and
analysis choices were selected on development. The primary statistic is the
mean through-seed macro-F1 difference between the matched spatial forecast
model with its fresh classification head and the matched direct model.
The experiment also measures the diagnostic benefit of actual future features,
standard MLP prediction, the two training-budget controls, the repeated-frame
controls, a clock baseline, the majority baseline, warning replay, and Qwen.

The frozen protocol is the full [PAPER-07 candidate](bottle-paper-07-candidate.md)
and [candidate manifest](bottle-paper-07-candidate.json). It was released
for one assessment on fresh scenes 760–909, with five attempts per scene.
There was no fitting, scaling, checkpoint selection, threshold selection or
paid inference on the assessment cohort. The earlier test remained sealed.

## Frozen sources and controls

- Integrated executable source: `0d118f7a9acff47d496b2b023d4862b5b11dc547`.
- H1 feature pipeline and role tests: `5d5b3a5d667f350ae1d56e5d25a8dac4361e3fd6`.
- H3 adapter: `6130808a3a1481f3a2c2c13a59ecbac81ae9546b`, Qwen runner:
  `1ac6f53d7f1730924d7559c577a9ad2e51c9dab6`.
- Millcreek shared root: `/millcreek/home/sunil/cv-bottle-holdout-paper07/outputs`.
  Freeze `freeze.json` SHA-256:
  `4381011cc6e60986a0c0a50e1146c2e7749215b639509a205a8634daec35a25b`.
  Release `release.json` SHA-256:
  `3bf2322295ddf53fed815d34c221af93296ab4b776ca277c35928d7c501d4bf4`.
- H1 plan SHA-256 `ac1d68d8ec8ca19cbd8c4b47835c8eab8017dac0573c25c7c390262fa080fa26`.
  H3 base plan SHA-256 `7f079614f23b6d7c20bd120de3667486a6f86bce867767833f3b1439b11ec797`.
- H2 development replay: `/millcreek/home/sunil/cv-bottle-holdout-scoring-20261217/outputs/dev-replay-04`;
  final receipt `f16a0f158186b3ace490d7f4ef2fa1820297451631514c3ef97ecb84228ece6b`.
  Log SHA-256 `1308e8e36dcf37cd6a44631e31982469cb6b87bda706e25f9ea9adb6e611093d`.

The development implementation reproduced the original spatial decisions and
all 18 classification control decision arrays across 1,429 validation windows.
Archived standard current-only, MLP forecast, oracle and clock probabilities
also matched within the original numerical replay criteria. The first CPU
attempt failed to align the repeated-frame archive; the second and third
attempts identified CUDA-to-CPU drift in the GPU-trained budget controls
(including one classification discrepancy). The owner selected the original
CUDA FP32 execution profile with TF32 disabled before release. On that
profile all six budget-control probability arrays matched bitwise, with zero
prediction discrepancies. Three targeted metric and warning tests passed.
See [qualification evidence](bottle-paper-07-preflight.md).

## Enrollment and membership audit

The independently verified roster contains 750 attempts across 150 unique
scenes. There are 7,397 at-risk causal endpoints with 7,201 matched endpoints.
The 196 omitted matched rows have both an unknown target and a missing exact
future endpoint. The matched target counts are 4,402 continue, 1,915 fail and
884 complete. The independently reproduced first-terminal inventory is 363
unrecovered misses, 98 tips, 11 off-target drops, 8 unstable placements, 221
stable upright placements and 49 censored attempts.

Roster SHA-256
`a5ca7474aaeb2f8b2f3de3a638a31712533aa591faf701f4a58658c46bb91e8a`.
The independent audit receipt at `h2-roster-review.json` has SHA-256
`96959e442d54edb654f34b7f3b192012ba2d9461e71fe6af3687f13d08b0ee4b`.
All derived labels matched the enrollment archive exactly, every matched
causal and future feature index corresponded to its exact inclusive endpoint
and no duplicate scene/attempt/endpoint keys were present.

The causal clip contains 16 consecutive RGB frames at native 20 Hz,
with scheduled inclusive endpoints 15 + 10k. The target is the first logged
recovery-aware terminal event in the following 40 frames, or a fully observed
continue target. Exact future clips end at t + 40. No post-terminal risk
endpoints are included. All matched-window arms use the same ordered roster.
The 4B still control receives exactly the latest RGB frame, and the repeated
V-JEPA control repeats the latest frame to 16 frames for separate extraction.

All model statistics use the fixed continue, fail, complete class order and
three-class macro-F1 with undefined class F1 set to zero. Qwen invalid and
exhausted responses remain in the denominator and contribute a false negative
to the true class. Equal seed averaging occurs after computation of each
seed-specific statistic. The 2,000 shared bootstrap draws sample sorted scene
IDs with replacement using NumPy default_rng(2026). Intervals are paired 2.5th
and 97.5th percentiles. Seed sample SD and bootstrap intervals measure distinct
sources of variation.
## Matched-window classification

Matched windows: **7,201**, 3-class counts in order continue, fail, complete: 4402, 1915, 884.
The causal warning stream contains 7,397 at-risk windows from 750 attempts and 150 scenes.

| Arm | Macro-F1 %, 95% whole-scene interval | Seed-specific % (2026–2028) or single score | Seed SD (pp) |
| --- | ---: | ---: | ---: |
| clip-current | 78.32 [76.60, 79.99] | 77.96, 78.58, 78.41 | 0.32 |
| clip-direct | 79.85 [78.31, 81.34] | 79.32, 80.46, 79.78 | 0.57 |
| clock | 59.02 [56.43, 61.62] | 59.02 | — |
| current | 78.42 [76.61, 80.10] | 78.32, 78.19, 78.74 | 0.29 |
| direct-budget | 79.75 [78.39, 81.12] | 79.26, 79.97, 80.03 | 0.43 |
| forecast | 78.71 [76.93, 80.39] | 79.09, 78.12, 78.92 | 0.52 |
| forecast-budget | 79.13 [77.48, 80.74] | 79.26, 79.26, 78.86 | 0.23 |
| latest-current | 73.40 [71.49, 75.21] | 72.97, 74.22, 73.02 | 0.71 |
| latest-direct | 76.24 [74.56, 77.83] | 76.61, 74.94, 77.15 | 1.15 |
| majority | 25.29 [24.41, 26.08] | 25.29 | — |
| oracle | 92.09 [90.92, 93.19] | 91.80, 92.44, 92.04 | 0.32 |
| spatial_direct | 80.04 [78.57, 81.48] | 80.35, 80.46, 79.31 | 0.63 |
| spatial_forecast | 79.11 [77.49, 80.77] | 79.48, 78.35, 79.51 | 0.66 |

| Paired contrast | Difference in macro-F1 (pp), 95% whole-scene interval | Defined draws |
| --- | ---: | ---: |
| clip-current_minus_latest-current | 4.91 [3.67, 6.20] | 2000 |
| clip-direct_minus_latest-direct | 3.62 [2.60, 4.70] | 2000 |
| forecast-budget_minus_direct-budget | -0.63 [-1.63, 0.30] | 2000 |
| forecast_minus_current | 0.29 [-0.35, 0.91] | 2000 |
| oracle_minus_current | 13.68 [12.14, 15.35] | 2000 |
| spatial_forecast_minus_spatial_direct | -0.92 [-1.75, -0.16] | 2000 |

### Post-hoc spatial forecast comparison with the standard current-only arm

Requested after the frozen assessment, this reporting-only contrast compares
the spatial forecast head against the standard current-only MLP head. This
comparison differs from the predeclared inference-capacity-matched spatial
direct contrast and is descriptive. The same 7,201 matched test windows,
150 scenes, three seeds and 2,000 paired whole-scene bootstrap draws are
used. The spatial forecast probabilities and the matched subset of current
probabilities are read from the hashed `scoring-v1/rows.npz` archive. Within
each draw, compute macro-F1 across the three fixed classes separately for
every seed, subtract current-only F1 from spatial forecast F1, then average
the three differences. The paired interval is the 2.5th and 97.5th percentile
of the 2,000 differences. The original stored scene weights were verified
exactly against the frozen draw generator. There was no training or
inference.

| Contrast | Difference in macro-F1 (pp), 95% interval | Seed-specific differences (pp) | Defined draws |
| --- | ---: | ---: | ---: |
| Spatial forecast minus current | +0.70 [−0.10, +1.48] | +1.16, +0.16, +0.77 | 2000 |
| Standard MLP forecast minus current (verification) | +0.29 [−0.35, +0.91] | +0.78, −0.07, +0.18 | 2000 |
| Actual-future oracle minus current (verification) | +13.68 [12.14, 15.35] | +13.48, +14.25, +13.30 | 2000 |

The two verification contrasts reproduced the frozen published values to
absolute fraction tolerance (2\times10^{-16}). The post-hoc spatial
contrast interval includes zero. The requested comparison is weaker as
a design control because the standard current-only head and the spatial
forecast system differ in architecture and access to spatial features.

Receipt `paper-07-ci-posthoc.json` under the shared root has SHA-256
`6df02e2539f4d54d3585dc0f71544f1b658b209405e3573ef0241fd2b7034ad6`.
It binds the frozen scoring receipt, ordered roster and exact unrounded
contrasts and seed values. To reproduce this arithmetic independently from
the fixed prediction archive, use the pinned scoring code and locked
training runtime on CPU.

```python
import numpy as np
from cv_final_project.bottle_holdout_score import confusion_draws
from cv_final_project.bottle_paper_metrics import SceneSummary, measure

path = "/millcreek/home/sunil/cv-bottle-holdout-paper07/outputs/scoring-v1/rows.npz"
with np.load(path, allow_pickle=False) as rows:
    mask = rows["matched"]
    y, scene = rows["target"][mask], rows["scene"][mask]
    draws = SceneSummary(rows["scene_ids"])
    np.testing.assert_array_equal(draws.weights, rows["scene_weights"])
    current = rows["current"].argmax(2)[:, mask]
    spatial = rows["spatial_forecast"].argmax(2)

def seed_samples(predictions):
    return np.stack([
        confusion_draws(draws, y, pred, scene)[1][:, 0]
        for pred in predictions
    ])

print(measure((seed_samples(spatial) - seed_samples(current)).mean(0)))
```

### Class-specific scores

Each cell contains precision, recall and F1 in percent, averaged equally over the available training seeds. Confusion matrices for every seed are in the hashed scoring receipt.

| Arm | Continue P/R/F1 | Fail P/R/F1 | Complete P/R/F1 |
| --- | ---: | ---: | ---: |
| clip-current | 86.94 / 80.71 / 83.69 | 60.54 / 65.95 / 63.07 | 82.14 / 95.21 / 88.18 |
| clip-direct | 85.39 / 84.02 / 84.66 | 64.27 / 63.64 / 63.84 | 87.20 / 95.32 / 91.05 |
| clock | 80.75 / 50.50 / 62.14 | 44.30 / 65.95 / 53.00 | 48.09 / 86.88 / 61.91 |
| current | 86.82 / 80.80 / 83.69 | 60.61 / 66.20 / 63.23 | 82.86 / 94.57 / 88.33 |
| direct-budget | 84.48 / 85.04 / 84.75 | 64.39 / 61.41 / 62.86 | 88.77 / 94.72 / 91.65 |
| forecast | 87.50 / 81.07 / 84.15 | 61.65 / 66.96 / 64.16 | 81.31 / 95.55 / 87.83 |
| forecast-budget | 86.90 / 83.45 / 85.13 | 63.77 / 64.65 / 64.19 | 81.81 / 95.36 / 88.06 |
| latest-current | 86.07 / 72.69 / 78.81 | 54.66 / 66.06 / 59.82 | 71.76 / 94.65 / 81.57 |
| latest-direct | 83.71 / 78.04 / 80.77 | 56.94 / 63.64 / 60.09 | 84.52 / 91.48 / 87.84 |
| majority | 61.13 / 100.00 / 75.88 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| oracle | 96.13 / 93.64 / 94.87 | 87.82 / 89.63 / 88.71 | 89.14 / 96.61 / 92.70 |
| spatial_direct | 86.34 / 82.17 / 84.17 | 62.21 / 66.96 / 64.43 | 88.56 / 94.76 / 91.51 |
| spatial_forecast | 87.19 / 82.17 / 84.58 | 62.43 / 66.89 / 64.53 | 83.44 / 93.82 / 88.23 |

## Warning replay

Denominators for success, failure and censoring are 221, 480 and 49 attempts.

| Development budget | Arm | Fixed threshold | False alarms % | Timely % | ≥0.5 s timely % | ≥1 s timely % | Too early | Missed |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | clock | 2.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0 | 480 |
| 0% | current | 0.94 | 3.62 [0.90, 7.21] | 28.54 [22.78, 34.19] | 14.17 [9.65, 18.81] | 4.79 [2.37, 7.47] | 7 | 336 |
| 0% | forecast | 0.91 | 1.81 [0.00, 4.35] | 33.96 [27.59, 40.27] | 19.58 [14.19, 25.11] | 8.75 [5.33, 12.47] | 9 | 308 |
| 5% | clock | 2.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0 | 480 |
| 5% | current | 0.84 | 7.69 [3.43, 12.39] | 43.54 [36.64, 49.80] | 27.71 [21.85, 33.84] | 12.71 [8.23, 17.52] | 17 | 254 |
| 5% | forecast | 0.82 | 9.05 [4.18, 14.80] | 46.25 [39.69, 52.38] | 28.54 [22.96, 34.19] | 15.62 [10.90, 20.54] | 20 | 238 |
| 10% | clock | 2.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0 | 480 |
| 10% | current | 0.75 | 16.74 [10.60, 23.47] | 51.04 [44.22, 57.47] | 37.50 [31.12, 44.12] | 21.46 [16.02, 27.48] | 25 | 210 |
| 10% | forecast | 0.77 | 11.31 [5.60, 17.39] | 50.62 [44.15, 56.95] | 34.58 [28.57, 40.71] | 19.17 [14.10, 24.64] | 23 | 214 |
| 20% | clock | 2.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0 | 480 |
| 20% | current | 0.67 | 23.98 [16.25, 32.29] | 55.42 [49.27, 61.56] | 42.71 [36.23, 49.36] | 27.92 [22.20, 33.90] | 35 | 179 |
| 20% | forecast | 0.71 | 17.19 [10.61, 24.23] | 53.33 [46.80, 59.47] | 36.67 [30.47, 43.00] | 24.58 [18.99, 30.58] | 30 | 194 |

| Landmark (inclusive endpoint frames) | Known target windows | Current % | Forecast % | Clock % |
| ---: | ---: | ---: | ---: | ---: |
| 15 | 750 | 41.29 [37.91, 44.41] | 40.21 [36.96, 43.26] | 29.79 [28.87, 30.59] |
| 25 | 750 | 40.02 [37.28, 42.65] | 39.35 [36.43, 42.04] | 20.02 [18.17, 21.82] |
| 45 | 745 | 52.34 [49.92, 54.68] | 52.90 [50.46, 55.10] | 21.60 [19.89, 23.29] |
| 65 | 428 | 52.29 [47.69, 55.81] | 53.86 [48.92, 57.71] | 30.82 [29.89, 31.68] |

The primary paired estimate is −0.92 pp [−1.75, −0.16]. Under this
fixed design the spatial forecasting arm performs slightly worse than the
matched direct arm. This agrees with the direction of the development
point estimate (−0.39 pp [−1.95, 1.21]). The large actual-future diagnostic
gain of 13.68 pp supports the value of future information when it is directly
available. It does not establish that the trained predictors recover the
necessary information. The standard MLP and budget-matched forecasting
contrasts have intervals crossing zero. Both real-clip controls outperform
their repeated latest-frame counterparts.

For warning replay, the development-selected threshold is applied to raw
failure probability with two consecutive eligible endpoints exactly 10
frames apart. The first qualifying alert is retained. A timely alert is
issued 1–40 frames before the logged terminal event. The primary 10%
development operating point realizes 16.74% and 11.31% fresh false alarms
for current and forecast respectively. Across all 480 failures the timely
forecast-minus-current difference is −0.42 pp [−3.56, 2.61]. The secondary
0%, 5%, and 20% operating-point differences are respectively +5.42 pp
[2.24, 8.77], +2.71 pp [0.00, 5.68], and −2.08 pp [−5.54, 1.38].
The realized false-alarm rates in the table show that the development
budgets do not automatically hold on the new cohort. Signed lead quartiles
among warned failures at the primary point are 0.50, 0.95, 1.40 seconds
for current (270 attempts), and 0.40, 0.90, 1.30 seconds for forecast
(266 attempts). Seven of the 49 censored attempts triggered each visual
arm. No late alerts occurred at any evaluated operating point. The clock
sentinel is 2.0 (always silent).

## Reproduction and raw evidence

All evidence is under the shared root above. The worker logs clean exits
and records source and UUID. The scoring command used the exact frozen
checkout on BS2 GPU 0, UUID `GPU-e2e1e952-fb87-773e-ce18-ef4b1fe0acb6`. The
other frozen supervised arms run on CPU, and the six GPU-origin budget
checkpoints use CUDA FP32 with TF32 disabled. Model checkpoints and their
train-only normalizers are verified against the development receipts before
inference. No optimizer is initialized. The scoring invocation was:

```bash
base=/millcreek/home/sunil/cv-bottle-holdout-paper07/outputs
cd /millcreek/home/sunil/cv-bottle-holdout-scoring-20261217
scripts/bottle-holdout-score-worker.sh assessment "$base/scoring-v1" 0 \
  GPU-e2e1e952-fb87-773e-ce18-ef4b1fe0acb6 \
  0d118f7a9acff47d496b2b023d4862b5b11dc547 \
  "$base/assessment-v1" "$base/freeze.json" "$base/release.json"
```

The command created one output directory and start/final receipt, and
completed at 04:21:52 UTC, 33 seconds after launch. Do not replay a
completed assessment into a new directory. The final receipt SHA-256
is `8abaa58f2053f71e9e33d8387ecdf189eb3600218d01e5a047f84640bcedf7c3`.
All bound file digests were independently checked after completion:

- `scoring-v1/summary.json` — per-arm class precision, recall, F1, seed
  scores and seed confusion counts (true rows, predicted columns
  continue/fail/complete/invalid; supervised invalid column is zero).
- `scoring-v1/rows.npz` — per-window logits-derived probabilities,
  exact labels, matched mask, scene IDs and shared scene bootstrap weights.
- `scoring-v1/warnings.json` — all fixed operating points, rates, paired
  uncertainty, alert counts and conditional signed lead quantiles.
- `scoring-v1/alerts.json` — first-alert frame, signed lead and status
  ledger for each attempt and fixed threshold.
- `scoring-v1/landmarks.json` — all four fixed-endpoint comparisons,
  eligibility counts, class counts and paired estimates.
- `scoring-v1.start`, `scoring-v1.finish`, `scoring-v1.log` — process
  identity, clean exit and execution log.

See the [feature extraction evidence](bottle-paper-07-features.md) and H3 device qualification receipts
for the exact extraction and Qwen commands and their measured runtime.
No paid API inference was used.

The frozen evaluator saves class probabilities, not intermediate predicted
embedding vectors. It did not compute predictor embedding MSE or cosine
distance relative to actual future or persistence. Those reconstruction
metrics are therefore not available for the held-out cohort. Development
reconstruction evidence remains in the existing experiment reports.

## Qwen assessment

Five Qwen arms completed all 7,201 matched windows with no invalid or
timeout responses. Independent cross-arm audit verified exact roster,
pixels, model/runtime provenance and token consistency. The 27B video
arm remained unavailable due to persistent CUDA driver initialization
failure before fresh requests. There are no 27B assessment predictions,
and the arm has no reported score.

| Fixed Qwen arm | Macro-F1 %, 95% whole-scene interval |
| --- | ---: |
| 0.8B video | 25.29 [24.41, 26.08] |
| 2B video | 7.29 [6.39, 8.16] |
| 4B video | 27.27 [26.02, 28.51] |
| 9B video | 39.53 [37.52, 41.26] |
| 27B video | Unavailable |
| 4B image | 25.29 [24.41, 26.07] |

The fixed 4B video-minus-image effect is +1.98 pp [1.16, 2.85].
The 9B video arm exceeds the majority baseline by 14.24 pp
[12.51, 15.75] and falls below the standard current-only classifier by
38.89 pp [36.48, 41.56]. None of the five completed Qwen arms predicts
fail on any assessed example. The 0.8B arm always predicts continue and
the 2B arm always predicts complete. All results are single fixed runs
with the same 2,000 whole-scene draws as the supervised analysis.
The [Qwen assessment report](bottle-holdout-qwen.md) gives class-specific
results, raw ledger identities, W&B links, operational qualification
receipts, failures, hardware scope and reproduction commands. The
reporting-only paired summary `qwen-paired-summary.json` binds the
independent audit and supervised receipt; SHA-256
`8f4aa2a8b5307d424dd6b57153a570c6da3a9aacc3d4a1c2e2a3e9e2d3663590`.
