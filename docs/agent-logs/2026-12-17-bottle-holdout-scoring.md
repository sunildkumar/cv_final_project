# 2026-12-17 — Bottle held-out scoring; Assessment execution

## Work and tooling

H2 implements and integrates the frozen scoring, checks the archived checkpoints
and normalizers, and calculates paired whole-scene estimates. H1 handles
enrollment and extraction, H3 handles Qwen inference, and the coordinator
controls release. Codex agents use Python, Git, SSH and the existing locked
runtime.

## Agent failures and corrections

The first CPU replay rejected the repeated-frame archive because the scorer
had selected matched windows in raw order. The existing training archive
concatenates train and validation positions. The scorer now uses its original
cohort loader. The independent reviewer also requested explicit floating
output arrays for the confusion-derived ratios.

## Human diagnosis and implementation

The owner specified the complete candidate slate, the fresh cohort, and
authorized idle hardware. No manual code review by a teammate is recorded yet.

## Verification and evidence

Development replay attempt 01 failed before model evaluation. No fresh data
has been accessed by H2. The archived inputs were verified against their
preflight receipt before the failure.

## Remaining limitations

Development replay, integrated freeze, independent review, supervised assessment,
and five-arm Qwen reporting have completed. The 27B Qwen arm is unavailable
after persistent GPU driver initialization failures. Held-out latent
reconstruction metrics were outside the frozen scoring output.

Development replay attempts 02 and 03 reached all inference arms. Attempt 02
failed with one CPU versus archived GPU budget decision difference. Attempt 03
identified direct-budget seed 2026 probability drift of up to 0.000686, even
with exact decisions for that seed. All spatial and clip/latest decisions
were exact. The owner directed the use of the original GPU execution profile.
Attempt 04 under the original CUDA FP32 profile (TF32 disabled) passed all 24
spatial and control checkpoint decision comparisons, and all six budget
probability comparisons were bitwise exact. Current, MLP, oracle and clock
probabilities also reproduced the development archive. Three new CPU metric
tests passed.

After freeze and one-time release, scoring independently reproduced all fresh
labels, ordered current/exact-future endpoint keys and all 7201 roster members.
The worker ran once at the integrated frozen source and exited zero after
33 seconds. All final receipt hashes matched. The independent development
warning and landmark comparison reproduced all archived fixed-point and
landmark results.

The [assessment report](../experiments/bottle-paper-07-assessment.md) records the
supervised results, primary and secondary effect estimates, operating points,
and evidence identities. Qwen device-specific qualification and inference
continue separately.

The owner requested PAPER-07-CI after scoring, a paired spatial forecast minus
standard current-only contrast over already-saved predictions. No model was
reloaded. The same scene weights and three seeds were reused, and previously
published MLP/current and oracle/current estimates reproduced to 2e−16
absolute fraction tolerance. The new estimate was +0.69619 pp,
95% interval [−0.10402, +1.48158] pp, labeled post-hoc in the assessment
report.

After H3 was interrupted, H2 took ownership of final evidence review at
the coordinator’s direction. Five Qwen jobs had completed, each with
7,201 valid responses. H2 did not modify jobs or run inference. The
reporting-only five-arm auditor passed exact manifest, token,
provenance and cross-arm pixel checks. A separate report computed
shared paired scene estimates from fixed predictions only. The 27B arm
remains unresolved and has no assessment response rows. Updated
[Qwen evidence](../experiments/bottle-holdout-qwen.md) and the
[consolidated assessment](../experiments/bottle-paper-07-assessment.md)
include the missing arm explicitly.

## Integration into main

Sunil requested merging the held-out results and a shorter README.
Codex linked the study guides and assessment report from the README.
The initial core suite failed during collection because the scoring module
imports optional PyTorch. The scoring tests now use the project's
pytest.importorskip convention. The core suite passed with 366 passed and
75 skipped. The encoder CPU suite ran the scoring tests and finished with
686 passed and nine skipped. These were software checks only. No new
human review of the results or rerun of the experiment took place.
