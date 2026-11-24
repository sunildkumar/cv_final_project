# 2026-11-24 — Synthetic pilot; Tickets

PR: [#11](https://github.com/sunildkumar/cv_final_project/pull/11).

## Work and tooling

The lead Codex agent used the project-local research orchestration skill to
assign ticket drafting to the `pilot_tickets` subagent. The subagent reviewed
the generator, feature pipeline, and model contracts, drafted the plan, and
revised it after Sunil clarified the experiment. The lead reviewed clip timing,
checked links, and prepared the documentation PR from `main`. It references the
model contract at the exact commit used for planning.

## Agent failures and corrections

The first draft used constant velocity for the main pilot and proposed a
separate leakage audit. After Sunil's feedback, the plan uses acceleration and
includes leakage checks in generation, caching, and loading. The loader
normalizes labels once. Evaluation reports errors in pixels separately.

## Human diagnosis and implementation

Sunil specified the preprocessing, fitting, and evaluation milestones, chose
acceleration for the pilot, and requested separate observed and ground-truth
future videos and one inference per example. Aditya owns project data. No human
implementation or formal review of this PR is recorded.

## Verification and evidence

- Checked the proposed timing against `MotionConfig`: 64×64 fails the visibility
  constraint and 80×80 passes, with 70.01 pixels of conservative travel against
  71 pixels available. This validates the configuration, not a new video export.
- Reviewed manifest pairing, split inheritance, and target timing in the plan.
  Frame 99 is +3 seconds from cutoff frame 72 and is local frame 26 in the future
  video.
- `make test PYTEST_ARGS=-q` passed on the PR base with 69 passed and 2 optional
  skips. The staged diff contained only the ticket document and this log.

## Remaining limitations

Planning only. Generator changes, embedding extraction, training, and evaluation
remain to be implemented and run. Compute allocation and fit budgets are open.
