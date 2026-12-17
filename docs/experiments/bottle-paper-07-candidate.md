# PAPER-07 prerelease candidate checklist

Status: **candidate only, release withheld**. The
[preparation ticket](bottle-paper-07-preflight-ticket.md) covers development
prerequisite checks. The [machine-readable candidate](bottle-paper-07-candidate.json)
records the artifact identities, measurement conventions and remaining gates. The owner has not approved a sealed evaluator or released
the named 150-scene fresh cohort. Both it and the old test remain untouched.

## Proposed measurement and comparisons

The primary question is whether the development-selected spatial forecast
method improves window macro-F1 over its inference-capacity-matched
direct classification control. Use the [matched Transformer replication](bottle-matched-transformers.md)
pair at seeds 2026–2028, using the fresh head trained on forecast features
for the forecasting arm. The older frozen D7 substitution is a different
readout and is designated a diagnostic. The two-stage selected pair had
different training objectives and total update budgets. PAPER-05 is the
separate training-budget control.

| Role | Proposed artifact and inputs | Prerelease decision or gate |
| --- | --- | --- |
| Majority | Class-prior counts from 33,043 matched training windows. Fixed continue decision. | Bind ordered class counts and tie rule. |
| Clock | Train-only one-second bins, 30 prior pseudo-counts, inverse-prior adjustment for decisions and original tie rule. | Bind exact counts and arithmetic, including unseen bins. |
| Current only | Standard fit-audit current-only checkpoints, 2026–2028, each with the archived train-only global normalizer. | Bind exact checkpoint paths and their source. |
| Matched direct | Archived end-to-end spatial direct checkpoints, 2026–2028. Current global and 4×4 spatial embeddings. | Seal the restored global/grid normalization artifact and cached-feature development replay receipt. |
| Matched forecast | Archived spatial predictor plus its fresh paired head at each seed. Same causal input modalities as matched direct. | Seal predictor/head, source, preprocessing, and the completed cached-feature parity receipt. |
| Actual-future oracle | Fit-audit teacher with exact t+40 actual future, seeds 2026–2028. Current global + true future global. | Diagnostic only. Pair with fit-audit current-only on matched keys. |
| Standard MLP forecast | Fit-audit MLP predictor and standard deployable classifier, seeds 2026–2028. | Proposed as a matched-window baseline and for PAPER-02 warning replay. The primary forecast contrast uses the matched spatial arm. |
| PAPER-05/05a | Budget-matched backbones/heads and real-clip versus last-frame repeated checkpoints. | Proposed as matched-window controls using all 18 verified checkpoints. PAPER-05a needs its own repeated-frame extraction. |
| PAPER-01/01a | Qwen BF16 checkpoint(s) and the predeclared 4B latest-frame control. | Propose all five video sizes and the 4B image arm on the same matched roster. Bind the completed runner, revisions and receipts. |
| PAPER-02/02a | Ordered causal warning replay from standard current, standard MLP forecast and clock. | Propose the 10% operating point as primary, and the 0%, 5% and 20% points plus fixed-landmark comparisons as secondary. |

The strongest development evidence on the spatial pair conditions on
validation-selected checkpoints. Direct uses earliest highest validation
macro-F1. Forecast uses earliest lowest validation embedding MSE for the
predictor and earliest highest validation macro-F1 for the fresh head.
The candidate keeps all seeds and uses equal-seed averaging. Any owner-approved
replacement before release must be explicit in the plan and cannot be based
on fresh outcomes.

The proposed default includes all table rows, pending owner acceptance.
PAPER-05a compares real clips with the latest frame repeated to 16 frames
before a separate V-JEPA extraction, for both global MLP and spatial
Transformer heads. This extra feature path applies to matched-window
classification only. PAPER-05 compares both frozen-backbone controls
using ordinary causal pooled inputs at inference. Qwen uses decoded RGB
with neither V-JEPA feature extraction nor any model-specific row filter.
The proposed Qwen slate is 0.8B, 2B, 4B, 9B and 27B video and 4B still.

The proposed warning replay uses logged confirmation and the published
10% validation operating point and secondary 0%, 5% and 20% operating points,
using fixed current/forecast thresholds .75/.77, .94/.91, .84/.82 and
.67/.71 respectively. The clock sentinel is 2.0 at every point. Report
realized false alarms on the fresh cohort, signed lead and coverage at
0.5 s and 1 s, alongside the four fixed landmarks at frames 15, 25, 45 and
65. The visible-onset extension remains outside the proposed slate pending
two independent reviews and adjudication.

## Data and preprocessing contract to seal

- Bind the existing development enrollment, cached features, labels, splits,
  normalizers and models to their exact byte digests. The fresh enrollment
  contract is the approved 150-scene collection and five attempts per scene.
  Verify fresh membership, disjointness and artifact manifests only after
  explicit fresh-cohort release. The old test never enters this plan.
- Freeze the Agentview geometry, decoder revision, orientation, pixel
  preprocessing, crop and scale, clip length 16, native rate 20 Hz and
  scheduled endpoints `15 + 10k`. Record exact causal frames `t−15..t`.
  The future target is exact `t+40`, with frames `t+25..t+40`. Specify
  nonfinite and missing-feature handling, and preserve video hashes and
  exact endpoint identity. Bind V-JEPA2 ViT-L FPC64-256 revision
  `b3c1679b7c34d3255ef3547f27c7b226aefab26f`, the locked processor/runtime,
  BF16/SDPA profile, padding policy, global and 4×4 pooling definitions,
  and transport/storage dtype. The spatial arms use the 4×4 grid in addition
  to global features. See the [continuous cache recipe](bottle-continuous-cache.md).
- Freeze the deterministic 15 cm grasp rule, recovery-aware first terminal
  inventory, precedence rules, native censoring horizon, and no
  post-confirmation risk time. Windows predict the first logged terminal
  within 1–40 frames, or continue only when the complete horizon is observed
  without an event. Separate unknown targets from missing exact future
  endpoints, reporting the intersection by split and available class.
  Use exact matched membership for primary comparison. Any broader
  causal-only secondary analysis requires its own denominator and scope.
- Review the completed bounded raw RGB-to-feature-to-decision qualification on development
  at frozen source, dtype and runtime. The [trace report](bottle-paper-07-preflight.md#bounded-raw-development-trace)
  ties the sampled raw frames, audited GPU pooling and cached-feature
  scorer. Use the existing development missing-future, native-censor and
  exact-boundary checks when reviewing the later role-aware evaluator.
  Qualify its actual hardware profile without opening fresh data. Use development timings
  and cache output sizes and actual future clip-count metadata after release
  to budget GPU and disk use. Do not assume a fresh clip count from a sealed
  directory. Bind all source revisions used in the pipeline, the dependency
  lock SHA, and platform/version receipts. Save a manifest of exact emitted
  train-only global and spatial stats at the normalizer's dtype. The old
  matched direct checkpoint does not embed those tensors. Use the restored
  and verified tensors documented in the [preflight report](bottle-paper-07-preflight.md#cached-feature-normalization-and-scoring-parity). Do not use a
  similarly named real-clip control as a silent substitute.
- Restrict held-out stages after release to creating the exact manifest,
  extracting only needed frozen features, and performing the single planned
  score. Permit mechanical retry of the same inputs and plan only. Save
  exclusions, failures, checksums, ordered window/attempt ledgers, device
  metadata, exact commands and the verification receipt for each stage.

## Frozen evaluator and reporting conventions

Use class order continue, fail, complete. Compute macro-F1 across the fixed
three classes, each with zero F1 where its denominator is zero. Publish
precision, recall and confusion counts, seed-wise metrics and sample SD
across the three training seeds, in addition to the mean. For single-score
arms report their single observed result. Pair classifications on identical
ordered scene, attempt, and endpoint keys. For uncertainty, use 2,000
whole-scene bootstrap draws of the sorted assessment scene IDs, sampled with
replacement by NumPy `default_rng(2026)`. Use the same draws for every
arm/seed contrast, compute F1 separately within seeds and then average
equally across seeds. Report 2.5th/97.5th percentile paired intervals,
valid draw counts for undefined metrics, and exact support. The primary
comparison is matched forecast minus matched direct. Oracle minus current
is the secondary fixed-access diagnostic. Validation intervals and seed SD
describe different sources of variation.

If warning replay is included, prerelease candidates are current .75,
forecast .77, and the always-silent clock sentinel 2.0 from PAPER-02's
prespecified 10% validation false-alarm budget. Freeze the three-seed mean
visual failure probability, raw clock probability, threshold comparison
and two consecutive eligible endpoints exactly 10 frames apart, issuing at
the second endpoint. Stop before first terminal or at censoring. Use every
causal endpoint observed at common risk, when coverage permits. Report
realized false alarms among successes, timely fraction among all failures,
too-early and missed outcomes, conditional signed lead distribution and
timely fractions at least 0.5 and 1 s in advance. Never reselect thresholds
on the fresh cohort. Logged confirmation is the default timing reference.
Visible onset requires a separately predeclared and completed reviewer
protocol and may stay out of the fresh freeze.

The owner requested Qwen evaluation on the same fresh examples as the
fixed supervised arms, pending arm approval and explicit cohort release.
Every selected Qwen size/input variant must use the identical immutable
matched scene, attempt, endpoint and truth register, in the same order,
with the same invalid-response denominator. Use exactly the recorded
causal clip or declared latest-frame input. Do not substitute or filter
examples for model-specific convenience. Verification and scoring stay
conditional on owner acceptance of the proposed slate. All six arms have completed development qualification.

For an approved Qwen comparison, bind model/dtype/server revisions and prompt/chat template
bytes, 16 ordered frames at 20 Hz or exactly the latest frame for the 4B
control, RGB geometry, fresh request state, decoding limits, output schema,
timeout retry and parsing behavior. Invalid or exhausted responses count
as errors on the full cohort. Freeze the invalid-response F1 and confusion
convention explicitly, including false negatives across the three true
classes. Validation ranking alone does not release any Qwen size.

## Required approval and next evidence

- Owner elects final required and optional comparisons, then reviews the
  independent development replay and per-arm coverage.
- Preserve the bound completed #92–94 development sources, files, and receipts when composing the assessment executor.
- Record a versioned machine-readable freeze with canonical JSON identity
  digest and separate file-byte SHA-256. Include code, pinned artifacts and
  validation receipts. Use a fresh immutable output path and include a
  one-time assessment receipt mechanism in the later executor.
- Obtain explicit release for the named fresh 150-scene cohort after the
  freeze and before any access. This candidate checklist and the development
  verifier do not alter release state.

The current development raw-event and window loaders deliberately enforce
the development role. A later authorized evaluator must implement and verify
an explicit distinct assessment role and reproduce development behavior
without relabeling fresh data as development. That evaluator is outside this
candidate preflight.
