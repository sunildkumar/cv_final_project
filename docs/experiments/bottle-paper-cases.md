# Qualitative bottle cases and blinded onset packet

PAPER-03 asks what images accompany successes, errors, and rescues. The
[protocol](bottle-paper-analysis-protocol.md) predeclares seed-2026 window
decisions, a seeded sample of two cases per eligible stratum, and preference
for distinct unused validation scenes. The two streaming strata instead
use the three-seed ensemble's primary warning point. All joins use the
1,429 matched validation windows and same replay as the [warning report](bottle-paper-warning.md).
The fixed pair teacher receives its original current input with predicted
or exact actual future, preserving the readout in rescue and counterexample
strata. RGB frames come from the continuous v1 development video manifest.
Video digests and matched exact window identities were verified.

| Stratum | Eligible windows / attempts / scenes | Selected |
| --- | ---: | ---: |
| Correct causal fail | 247 / 80 / 29 | 2 |
| Causal miss and fixed-teacher rescue | 70 / 41 / 22 | 2 |
| Error persists on all four readouts | 51 / 35 / 19 | 2 |
| Forecast false fail | 207 / 86 / 26 | 2 |
| Forecast degrades correct current call | 94 / 63 / 25 | 2 |
| Actual future degrades fixed-teacher prediction | 27 / 19 / 13 | 2 |
| Missed streaming warning | 33 / 33 / 18 | 2 |
| Streaming false alarm | 5 / 5 / 4 | 2 |

All 16 selected cases span distinct scenes. The image sheet separates the
two causal input boundaries from the two actual-future clip boundaries and
the logged confirmation. It illustrates that isolated correct fail
classifications can still miss a warning under the two-endpoint persistence
rule. For example, scene 79 attempt 2 is correctly classified at frame 45
by the standard seed-2026 pipelines, but its ensemble never issues before
frame 51. In scene 89 attempt 3, the teacher predicts fail on the forecast
and continue when shown the actual future, a counterexample to one-way
rescue. These cases are illustrative and were deliberately selected by
decision strata. No human review notes or adjudications are recorded.

## Blinded visible onset

PAPER-03a prepared the review cohort from the event and grasp-review
inventories without using model scores. Thirteen clips were selected across
13 scenes: 3 unrecovered misses, 3 tips, 2 off-target drops, 1 unstable
placement, 1 successfully recovered miss, and 3 cases from the earlier
grasp review's 13 linked validation entries. The two rarer failure strata
and recovered validation stratum exhaust available examples. The ambiguity
enrichment uses the prior review inventory and does not adjudicate its cases.

The reviewer packet contains randomly ordered anonymized videos with
absolute zero-based frame overlays, two independent blank ledgers and the
visible onset rubric. Every clip matched the planned frame count and 20 Hz
rate. Each reviewer records visible subtype, a frame or interval, ambiguity,
occlusion, evidence and later recovery. The analyst-only unblinding map
contains episode IDs, logged times and enrollment strata. Keep it outside
the packet. After both reviews, compare availability, label and interval
agreement, retain the raw annotations, and adjudicate before unblinding.
No independent human review has been completed, so onset-relative lead,
agreement and sensitivity to interval endpoints are pending. The alert
ledger and thresholds are already fixed for computing those measures.

## Reproduction and evidence

On Bumbershoot2, use the locked CPU runtime documented in the
[warning report](bottle-paper-warning.md). The checksum-bound packet source
is `58905bbbcdb7ce697e6bc99e5221e9243885e15d`. The selected cohort
matches the original blinded selection byte-for-byte. Use the case renderer
on the analysis PR branch for the final formatted sheet. Set each output
to a fresh absolute path.

```bash
root=/millcreek/home/sunil
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1
export UV_PROJECT_ENVIRONMENT="$root/.local/share/cv_final_project/s5-lightning-cu128"
uv_bin="$root/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
events="$root/cv-bottle-raw-events/outputs/events.json"
plan="$root/cv-bottle-raw-cache/outputs/v1/plan.json"
"$uv_bin" run --project training --locked --no-sync python -m cv_final_project.bottle_paper_cases \
  "$events" "$plan" blind "$root/cv-bottle-cache-pilot/outputs/grasp/review.csv" "$BLIND_OUT"
"$uv_bin" run --project training --locked --no-sync python -m cv_final_project.bottle_paper_cases \
  "$events" "$plan" cases "$ANALYSIS_OUT" "$CASE_OUT"
```

The evidence root is
`bumbershoot2:/millcreek/home/sunil/cv-bottle-paper-analysis.9X5qm7/outputs/`.
The blind command generates the private return instructions, the two blank
review ledgers and the FFmpeg-rendered clips. It packages only these allowlisted
review files with fixed ZIP metadata and writes a SHA-256 sidecar. Reviewers use
only `onset-review-bound/blinded-onset-review.zip`. The private map is
`onset-review-bound/analyst-unblinding.json` and sits outside the ZIP. The final contact sheet and cases
manifest include score-derived strata and belong outside the blinded packet.

The blinded packet's `return-instructions.md` routes each assigned CSV
privately back to the analysis coordinator. It contains no confirmation
timestamps, model outputs, or unblinding map. Source input hashes are
`7f65a8a6b5df112d098ecb777cd06b5776863d6d54be7465d4fcf64fdc05dc60`
for the continuous v1 development video plan and
`316b0106649462a54239fe19c0d013e10e08b01a45eff0c6e69504f0d4ae7212`
for the linked earlier grasp review CSV. Each selected case records the
source video digest in its analyst manifest.

The final score-based case sheet is in `cases-a0bca1e/` at the evidence root
and was rendered from `a0bca1e04289975938324c74b36191ad88257d73`. Human review
notes remain intentionally blank.

The bound ZIP SHA-256 is
`39806678b1b039aecf9d12ba60dd03698231464f582cc9419160f095e49b206a`.
The locked BS2 rerun verified its checksum, listed all 17 expected files,
and reproduced the analyst enrollment map without including it in the ZIP.
