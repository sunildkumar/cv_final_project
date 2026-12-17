# Causal warnings and elapsed-time controls on bottle validation

PAPER-02/02a asks whether predicted-future embeddings provide earlier
warnings at comparable false alarms. The selected comparison uses the
standard MLP forecast pipeline from the [fit audit](bottle-fit-audit.md),
with the separately trained current-only head and a train-only clock lookup.
These are frozen full-training seeds 2026, 2027 and 2028. Warning probabilities
average the three seeds before alerting. Landmark metrics average scores
across individual seeds. No new visual fits or checkpoint selection.

## Cohort and replay

The continuous v1 development cache has 700 training scenes and 30 validation
scenes. The train-only clock uses 33,043 windows with one-second bins and
30 prior pseudo-counts. Replay uses its unadjusted smoothed failure probability,
while classification uses the prior-adjusted decision and archived tie rule.
Visual input is the latest 16 Agentview frames at 20 Hz. Archived classification
membership and probabilities reproduce for 1,429 matched validation windows.
The warning grid has 1,449 causal endpoints from 150 attempts (88 confirmed
failures, 57 confirmed successes, 5 censored). The extra 20 endpoints have
both unknown horizon labels and missing exact futures. They are still usable
for causal replay. All three arms use exactly the same risk time, including
post-native observations before a confirmed terminal under the pilot definition.

Replay starts on the first eligible clip and stops strictly before confirmation
or at the last native observation for a censored attempt. Two consecutive
probabilities at or above threshold on the 0.5 s grid issue an alert at the
second endpoint. One first alert per attempt counts. Timely means 1–40 frames
before the terminal. Late alerts cannot occur under the preterminal cutoff.
The grid sweeps 0.00 to 1.00 by 0.01 plus an always-silent sentinel. At each
success false-alarm budget it maximizes timely failures, then minimizes false
alarms, then chooses the higher threshold. The [prespecified protocol](bottle-paper-analysis-protocol.md)
sets 10% as primary.

## Results

| Budget | Current threshold | Current false alarms | Current timely | Forecast threshold | Forecast false alarms | Forecast timely | Forecast minus current, percentage points (95% scene interval) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | .94 | 0/57 | 24/88 | .91 | 0/57 | 32/88 | +9.09 [1.35, 17.00] |
| 5% | .84 | 2/57 | 35/88 | .82 | 2/57 | 47/88 | +13.64 [3.75, 25.61] |
| **10%** | **.75** | **5/57** | **49/88** | **.77** | **5/57** | **52/88** | **+3.41 [−3.00, 10.84]** |
| 20% | .67 | 11/57 | 56/88 | .71 | 10/57 | 54/88 | −2.27 [−8.75, 3.80] |

The 5% operating points both realize 3.51% false alarms on validation.
The paired interval at that point describes the fixed validation-selected
thresholds. Across budgets the contrast varies, including the primary area's
interval spanning zero. Resampling uses 2,000 paired draws of the 30 scenes,
keeps thresholds fixed, and excludes undefined draws. It does not quantify
threshold selection uncertainty or guarantee a holdout false-alarm rate.
The clock takes the silent sentinel at each budget, warning 0/88. At threshold
.23 its maximum timely fraction was 61/88 (69.32%) with 57/57 successes
false-alarmed. The full clock sweep is retained with the visual sweeps.

At the primary point the visual false-alarm estimates are both 8.77%, with
95% scene intervals [0.00, 21.67] current and [1.69, 18.06] forecast.
Each has three too-early alerts. Misses are 36 current and 33 forecast.
Among all 88 failures, 35 current and 40 forecast are timely with at least
0.5 s of lead. At least 1 s was achieved for 20 attempts by each arm.
Among alerted failures, median signed lead was 0.85 s for both (52 current,
IQR 0.44–1.31 s; 55 forecast, IQR 0.50–1.33 s). Alerts earlier than
the 2 s horizon remain included in these conditional medians. Censored
attempts alerted 1/5 current, 2/5 forecast, 0/5 clock. Their uncertainty
has only 1,918 defined scene draws and remains very wide. These are times
against logged confirmation. Visible-onset leads depend on independent review.
No model inference latency was timed by the replay. A separate calculation
from the raw traces verified all 1,800 saved alert outcomes and legal risk
endpoints, including two current and one forecast primary-point alerts
exactly 2 s before confirmation.

The first scheduled grid point at or after each landmark excludes earlier
terminals and any unknown target. At these landmarks no complete window had
an event in the upcoming 2 s. The fixed three-way macro-F1 assigns that
unsupported class an F1 of zero. Full per-class precision/recall, support
and paired contrasts are in `landmarks.json`.

| Landmark (actual endpoint) | Attempts / scenes | Continue / fail / complete | Earlier terminals | Clock F1 | Current F1 | Forecast F1 | Forecast minus current, pp (95% scene interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First (frame 15) | 150 / 30 | 127 / 23 / 0 | 0 | 30.57% | 43.35% | 44.62% | +1.27 [−3.21, 5.20] |
| 1 s (25) | 150 / 30 | 98 / 52 / 0 | 0 | 17.16% | 41.21% | 38.67% | −2.54 [−6.43, 1.49] |
| 2 s (45) | 150 / 30 | 86 / 64 / 0 | 0 | 19.94% | 55.42% | 55.78% | +0.35 [−1.18, 2.23] |
| 3 s (65) | 98 / 29 | 81 / 17 / 0 | 52 | 30.17% | 59.91% | 58.18% | −1.73 [−5.94, 0.87] |

If this ensemble enters the fresh assessment, the prerelease plan should
seal the selected threshold(s), exact three component checkpoints, posterior
averaging, clock table and score transform, causal grid and persistence/censor
rules. It should carry the primary pair .75/.77 as fixed values and identify
any secondary budgets before release. No held-out data was accessed.

## Reproduction and evidence

Checkout `13e020b3204748589eafa0bd636516a487bf95ad` on Bumbershoot2.
Run CPU PyTorch 2.11.0+cu128 in the existing locked training runtime with
CUDA hidden. Artifacts are under
`bumbershoot2:/millcreek/home/sunil/cv-bottle-paper-analysis.9X5qm7/outputs/analysis-13e020b/`.
`run.json` records input hashes, dependency versions, checkpoint metadata,
and archived replay checks. `rows.npz` carries row membership and scores
and paired scene resampling weights. `episodes.json` and `alerts.jsonl`
record risk coverage and per-attempt alerts at the four budgets.
`warnings.json` and `landmarks.json` contain the full results.

```bash
root=/millcreek/home/sunil
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export UV_PROJECT_ENVIRONMENT="$root/.local/share/cv_final_project/s5-lightning-cu128"
uv_bin="$root/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
"$uv_bin" run --project training --locked --no-sync python -u -m cv_final_project.bottle_paper_analysis \
  "$root/cv-bottle-stream-pilot/outputs/pilot" "$root/cv-bottle-raw-cache/outputs/v1/pooled" \
  "$root/cv-bottle-raw-events/outputs/events.json" "$root/cv-bottle-fit-audit/outputs" \
  "$root/cv-bottle-weighted-123f28/outputs/weighted" \
  "$root/cv-bottle-oracle-diagnostics-93c0701/outputs" "$OUT"
uv run --no-project --with matplotlib==3.11.2 python scripts/plot-bottle-paper-analysis.py "$OUT" "$FIGURES"
```

Set `OUT` to a fresh path. Use the plot script on the analysis PR branch.

The server-only inputs are bound to these file-byte SHA-256 digests.

| Input | SHA-256 |
| --- | --- |
| `cv-bottle-raw-events/outputs/events.json` | `b1aa132168bea65c94ff803a619035cf4adb5e6d226eb1454abc28d3ae0ab85b` |
| `cv-bottle-raw-cache/outputs/v1/pooled/index.json` | `7b95873b46fc4aa5c6acbe10a086537087fad8dd8f193c066d7b088229fae49f` |
| `cv-bottle-raw-cache/outputs/v1/pooled/global.npy` | `07e33fe2e65e4f08f660b6c731aa301c955e875bb44887f4caadefc398848793` |
| `cv-bottle-stream-pilot/outputs/pilot/labels.npz` | `ddc860d77396267e76f31ee5fb1efac71f8a89a78974e96b9b64722362d36844` |
| `cv-bottle-oracle-diagnostics-93c0701/outputs/evidence.npz` | `5f27c10ac96e0be3b72952943ec53cb9eddc9428b9b18d14f0b5f2c039325402` |

The completed BS2 plot files are in
`cv-bottle-paper-analysis.9X5qm7/outputs/figures-final/` under the same
Millcreek root. They used Matplotlib 3.11.2 from a cached Python 3.12
environment. The separate alert verification is recorded in
`analysis-13e020b/independent-replay.log`.
