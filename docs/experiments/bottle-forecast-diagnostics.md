# What frozen forecasts preserve from the LIBERO bottle oracle

At 0.8 s before release, the stable–unstable mean gap in the frozen
oracle's future contribution was **4.96 logit units** with actual future
features, **0.33** with the MLP forecast, and **0.52** with the Transformer.
The paired losses in separation were **4.63 [2.74, 7.16]** and
**4.43 [2.34, 7.18]** logit units, respectively. Both forecasts reduced
global feature MSE by **43.2%** versus identity and also reduced MSE along
the oracle's future direction. They retained **15.1%** and **25.5%** of
actual-future variance along that direction, compared with **58.6%** and
**62.3%** of the total feature variance. The comparisons use the same
60 attempts in 24 held-out scenes from LIBERO Goal 2.

## Data and replay

This exploratory analysis follows the [actual-future oracle](libero-bottle-oracle.md)
and [feature forecasting](bottle-dynamics.md) experiments. It uses the
original frozen collection manifest
`1add7bc382e4d35a5913178346004ed52ecbd209f25245aaa194c4a94978e6db`
and split plan
`409b9a47753531bc94b3946867924bb42f67eabc3d1e2db8468bae46c965ce7d`.
The split assigns 140/30/30 scenes to train/validation/test. The test
intersection contains 38 stable and 22 unstable attempts in 24 scenes
with a measured release and a full set of clips. Inputs are from the
same frozen V-JEPA 2 encoder and use the same 16-frame clips at 20 Hz.
The five leads are 0.2, 0.4, 0.8, 1.6 and 2.0 s before release. The
future clip ends 2.0 s after each current clip. The MLP and Transformer
forecasts are the exact pooled vectors from the original CUDA scoring
bundle, produced at the single seed 2026 with validation-selected
checkpoints (epochs 27 and 14 at learning rate 0.0003).

For each lead the combined oracle holds the current feature, train-set
means and scales, classifier weights and bias, and validation threshold
fixed. The only substitution is in the future slot. The four inputs
are actual future, identity (the original current embedding copied
into the future slot), MLP forecast and Transformer forecast. The
identity control runs through the combined oracle's future-slot scaler
and weights. The separately fitted current-only head from the original
experiments uses its own scaler, weights and threshold. A future-only
sensitivity check substitutes each embedding into both duplicated slots
of the already fitted actual-future-only head and keeps all its fitted
parameters and thresholds fixed.

The replay makes a single scoring pass per substitution, head and
lead. There is no fitting, checkpoint reselection, threshold
recalibration, new encoding, or additional data collection. It verifies
the cache plan, payload, selection, checkpoints and original score
bundle digests. Episode order, outcomes, scene IDs and bootstrap draws
match between both original scored artifacts. For both fixed heads,
all 300 original actual-future logits per head, all five thresholds
and all 2,000 bootstrap score pairs at each lead reproduced exactly.
The analysis ran on the bumbershoot2 CPU with CUDA hidden and no W&B
logging. The original artifacts record the training and score runs.
[Oracle W&B score run](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/og5yzltf) · [Dynamics W&B score run](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/wmmkxnq6)

## Measures

For the frozen combined head, the future contribution in logit units is
`((z - mean_future) / scale_future) @ weights_future`. The raw feature
direction is `weights_future / scale_future`; the future-only head sums
both raw slot directions for its repeated input. The bias and current
contribution remain part of the joint logit. The analyzer verifies
that the isolated terms reconstruct the joint logits. A future
substitution changes the joint and isolated scores by the same amount
for each attempt because the current term is held fixed. Their
correlations and variances can differ across attempts.

- **Classification.** Balanced accuracy (BA) uses the original validation
  threshold and the original positive label. Average precision (AP) uses
  the original noninterpolated precision–recall step area, grouping tied
  scores. AP does not depend on the classification threshold.
- **Score preservation.** Pearson correlation and RMSE compare paired
  substituted and actual scores. Error is substitute minus actual.
  Standard deviations and variances use population normalization.
  The score variance ratio is substituted divided by actual variance
  across attempts. The report artifact also gives counts of threshold
  disagreements and within-outcome means, spreads and error measures.
- **Feature preservation.** The directional MSE averages squared
  differences of projections onto the unit raw direction. Global MSE
  averages squared differences over attempts and all 1,024 raw coordinates.
  Their ratios to identity compare how each forecast changes each error
  measure on the same attempts. Global variance retention divides
  substituted by actual summed coordinate variances (covariance trace).
  It describes across-attempt spread, whereas MSE measures paired
  agreement. Unit projection is undefined when the raw direction norm
  is at most `1e-12`. Ratios with a zero reference and Pearson
  correlations with constant scores are also undefined.
- **Uncertainty.** Reuse the 2,000 original PCG64 seed-2026 draws of 24
  scenes with replacement, taking all eligible attempts of each sampled
  scene. Compute in-draw BA, AP, stable and unstable means and their
  differences before taking the 2.5th and 97.5th percentiles. Gap
  shrinkage is the actual gap minus the substitution gap on the same
  scene draw. Draws lacking a label do not contribute to two-class
  measures. All 2,000 draws were usable. Intervals are pointwise.

## Frozen combined head results

BA and AP are percentages. Brackets in the primary table are 95%
scene-bootstrap intervals. Paired deltas are in percentage points.

| Future slot at 0.8 s | BA | AP | Δ BA vs actual | Δ AP vs actual |
| --- | ---: | ---: | ---: | ---: |
| Actual future | 84.3 [74.3, 94.0] | 95.8 [89.4, 99.7] | 0 | 0 |
| Identity | 51.3 [50.0, 54.4] | 76.4 [59.3, 91.0] | −33.0 [−42.6, −22.4] | −19.4 [−35.6, −6.0] |
| MLP | 67.2 [54.4, 80.0] | 79.8 [69.5, 90.5] | −17.1 [−31.6, −3.9] | −16.0 [−24.2, −6.8] |
| Transformer | 57.5 [44.9, 68.2] | 74.9 [63.7, 87.4] | −26.8 [−40.7, −14.8] | −20.8 [−30.2, −9.6] |

At 0.8 s, the MLP gained 15.9 BA points [3.5, 28.8] and 3.4 AP points
[−7.1, 17.2] versus identity. The Transformer gained 6.2 BA points
[−5.7, 16.7] and lost 1.4 AP points [−12.9, 12.2]. Both forecasts fell
below the actual-future ranking by AP, which is threshold independent.
The frozen-oracle comparison measures information expressed by this
actual-future head. The earlier dynamics experiment fitted heads directly
on forecasts and used those heads' own validation thresholds.

| Lead | Actual BA / AP | Identity BA / AP | MLP BA / AP | Transformer BA / AP |
| ---: | ---: | ---: | ---: | ---: |
| 0.2 s | 90.2 / 97.6 | 53.3 / 79.2 | 62.0 / 80.8 | 77.2 / 78.6 |
| 0.4 s | 82.3 / 93.1 | 50.0 / 78.6 | 61.2 / 79.6 | 62.0 / 80.1 |
| 0.8 s | 84.3 / 95.8 | 51.3 / 76.4 | 67.2 / 79.8 | 57.5 / 74.9 |
| 1.6 s | 63.9 / 79.8 | 52.5 / 70.1 | 56.0 / 68.1 | 61.2 / 73.4 |
| 2.0 s | 65.4 / 78.5 | 57.3 / 72.9 | 58.1 / 75.9 | 64.5 / 80.9 |

The paired BA and AP losses versus actual future both exclude zero at
0.2, 0.4 and 0.8 s for both forecasts. At 1.6 and 2.0 s, those intervals
include zero. The JSON includes absolute and paired uncertainty at
every lead for both heads.

### Score and feature spread at 0.8 s

| Future slot | Pearson r, future / joint | Logit RMSE | Variance retained, future / joint / global | Directional MSE (% of identity) | Global MSE (% of identity) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Identity | 0.49 / 0.60 | 4.46 | 24.3% / 37.3% / 90.5% | 0.11742 (100%) | 0.02478 (100%) |
| MLP | 0.54 / 0.63 | 3.49 | 15.1% / 26.0% / 58.6% | 0.07195 (61.3%) | 0.01408 (56.8%) |
| Transformer | 0.45 / 0.58 | 3.64 | 25.5% / 34.5% / 62.3% | 0.07841 (66.8%) | 0.01408 (56.8%) |

The forecasts reduce directional MSE by 38.7% and 33.2% versus identity
while compressing the actual-future contribution. The MLP preserves
more paired score agreement than the Transformer by RMSE and Pearson
correlation at this lead, even though its scores span a smaller
fraction of the actual variance. The global feature MSE values are
nearly equal. The all-lead plots show both variance retention relative to
actual and MSE relative to identity.

### Stable–unstable separation at 0.8 s

| Future slot | Stable mean error ± error SD | Unstable mean error ± error SD | Future-score SD, stable / unstable | Stable minus unstable gap [95% CI] | Paired gap loss [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Actual future | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.41 / 5.11 | 4.96 [2.60, 8.11] | 0 |
| Identity | −4.30 ± 1.39 | +0.08 ± 4.35 | 1.50 / 2.62 | 0.58 [−0.72, 2.08] | 4.38 [2.22, 7.36] |
| MLP | −1.90 ± 1.27 | +2.73 ± 4.09 | 1.38 / 1.86 | 0.33 [−0.72, 1.46] | 4.63 [2.74, 7.16] |
| Transformer | −1.32 ± 1.47 | +3.11 ± 4.45 | 1.79 / 2.40 | 0.52 [−0.62, 1.78] | 4.43 [2.34, 7.18] |

All cells use logits. The forecasts lower the stable mean and raise the
unstable mean relative to actual future. Both reduce within-class
spread among unstable attempts. Their per-attempt projected MSE for
unstable outcomes rises from 0.11203 under identity to 0.14278 for the
MLP and 0.17398 for the Transformer. The pooled directional MSE
improvement reflects larger error reductions on stable attempts.

### Future-only sensitivity

With the separately frozen actual-future-only head, 0.8 s BA/AP was
84.3%/94.8% for actual future, 50.0%/69.4% for identity,
57.3%/72.4% for MLP and 61.7%/70.4% for Transformer.
Compared with actual future, the paired BA change was
−27.0 [−38.6, −17.0] points for MLP and −22.6 [−34.7, −12.5]
for Transformer. Both forecasts had lower AP than actual future, with
paired changes of −22.4 [−32.0, −8.6] and −24.4 [−34.3, −10.5]
points. The stable minus unstable mean gap fell from 8.18 logit units
to 1.41 (MLP) and 1.43 (Transformer) on this head's distinct scale.

## Artifacts and reproduction

The frozen replay is at
`bumbershoot2:/millcreek/home/sunil/cv-bottle-diagnostics/outputs/frozen-forecast-f8e45b4/`.
`results.json` contains all 40 head/method/lead rows and intervals.
`scores-and-bootstrap.npz` contains membership, logits, future
contributions, raw directions, thresholds, original draws, classification
replicates and class-mean replicates.
`artifact-sha256.txt` inventories the raw results, independent review
receipt and figures. The figure files are available as PNG and vector
PDF under `figures/`.

| Figure stem | Contents |
| --- | --- |
| `bottle-oracle-scatter-0p8s` | Primary-lead matched-axis score scatter, colored by outcome, with agreement diagonal and original validation threshold on both axes |
| `bottle-oracle-scatter-all-leads` | The same scatter across all five leads with common axis limits |
| `bottle-oracle-outcome-separation` | Outcome means and paired loss of mean separation at 0.8 s, with scene-bootstrap intervals |
| `bottle-oracle-variance-and-error` | Future score, joint logit and global variance retention, and directional/global MSE relative to identity |

| Artifact | SHA-256 |
| --- | --- |
| Oracle test feature payload | `313a8372718394da5075f928bc3c0f449453d81510ae6b6e400ef07d8b74a85a` |
| Oracle frozen selection | `1464781106cc424ce33353324f0ccf8e00c651328209949913a67956c73057d5` |
| Oracle scored archive | `1bb1a191e211b1bb891b9e5a0a082d3b6987371d57de61d0020fa9fed980a38b` |
| Dynamics scored archive | `ca0ae9b80d5d1e307ee7af3dc8fdb034d302ac4fe1864bb6fb28cc1edb267a34` |
| `results.json` | `c3a1b5eeef3c761a6344202c2058bd49cce9f46ff54a41b747e2efc0e96cc52b` |
| `scores-and-bootstrap.npz` | `7e7ae3dc4f5d94f2764f2ef48d63b6572e4722fe1f297977d4e2958ce6521027` |
| `independent-audit/reference-results.json` | `07cdfd2684b2a2caae94e3f60c1d62c0337bf85ae4bddc9d76aec57a550583ac` |

Run from a normal checkout on bumbershoot2. The original result was
measured with NumPy 2.5.5 in the existing locked training environment
with CUDA hidden. The score program requires exact original-logit
reproduction, so use the canonical runtime and BLAS settings below.

```bash
git switch --detach f8e45b4554ff9664245c4ea0282488a1ddaf9f3b
oracle=/millcreek/home/sunil/cv-bottle-oracle/outputs/production-f370d37.JWsvHZ
dynamics=/millcreek/home/sunil/cv-bottle-dynamics-fit/outputs/production-003e81e.WDqWCz
mkdir -p outputs
root=$(mktemp -d "$PWD/outputs/forecast-diagnostics.XXXXXX")
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-lightning-cu128"
"$uv" run --project training --locked --no-sync python \
  -m cv_final_project.bottle_diagnostics "$oracle" "$dynamics" "$root/evidence"
git switch --detach 0c49dc3
"$uv" run --no-project --python 3.12 --with matplotlib==3.10.7 python \
  scripts/plot-bottle-diagnostics.py "$root/evidence" "$root/figures"
```

The independent reviewer built a NumPy and standard-library reference
from the sealed inputs and compared all 40 metric rows, all 2,000
scene draws, and the class means, gaps, errors and variance diagnostics.
The receipt and reference implementation are in `independent-audit/`.

## Scope

This is a post-hoc analysis of one simulated task, one observed
collection and one seed. The original oracle and dynamics experiment
already used these test scenes. Eligibility covers 60 of 150 assigned
test attempts. The 0.2 and 0.4 s actual-future clips overlap part of the
endpoint stability window. At 0.8 s the actual-future clip ends at
release +1.2 s, before that window. The release-aligned evaluation
assumes knowledge of the release time. The forecasts use the current
clip as input.

This analysis measures preservation along a specific frozen linear
direction under an input substitution. Forecasts can shift the feature
and score distributions relative to that head's fitting data. The
results do not establish that outcome information is absent from all
forecast dimensions, identify a cause of the compression, or compare
forecast methods on fresh scenes. The intervals account for scene
sampling of the fixed outputs and do not account for training-seed
variation.
