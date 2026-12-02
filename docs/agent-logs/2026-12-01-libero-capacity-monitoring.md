# 2026-12-01 — LIBERO capacity; Training and validation monitoring

PR: [#40](https://github.com/sunildkumar/cv_final_project/pull/40)

## Work and tooling

A Codex implementation subagent worked in an isolated local worktree stacked
on the exact PR #39 revision. The parent retained responsibility for the
frozen baseline runs. The new opt-in workflow records a separate width/depth
plan, reuses the existing cache bundles, and logs comparable train and
validation measures. The monitored current-size control and larger proposals
use the same fitter with a candidate-specific single-video qualification.
Sunil also requested independent gates so a blocked architecture would not
hold other fits. Passing per-model gates bind the same capacity plan and code
revision to just that model. Failed attempts keep a standalone report.

## Agent failures and corrections

No implementation failure was observed in the completed local tests. The
implementation distinguishes the existing optimizer minibatch BCE from the
new evaluation-time macro-task train BCE to avoid a misleading gap comparison.

## Human diagnosis and implementation

Sunil requested investigation of joint width/depth changes and visibility
into possible underfitting and overfitting. No human code implementation or
review of this PR is recorded.

## Verification and evidence

- The focused offline fixture checks both the current control and a joint
  expansion, matches the frozen protocol and gate, and verifies that training
  and selection can finish with the test cache absent.
- CPU model construction verifies production parameter counts for both
  proposed expansions and separates the extra auxiliary head parameters.
- Curve checks verify the declared cadence, validation-only checkpoint
  choice, recorded class support, and rejection of an altered curve on reuse.
- An injected transformer failure leaves its own report while the MLP and
  auxiliary GRU independently qualify and fit. The fixture rejects wrong-model
  gates and changes to the plan, revision, fit evidence, or auxiliary evidence.
- The full locked offline CPU suite passed with 335 passed and 5 skipped.
  CUDA was hidden. No GPU or server was accessed.

## Remaining limitations

Candidate sizes are provisional. No production capacity fitting, latency
measurement, or comparison has run. The exact PR #39 baseline runs and caches
were not altered, and held-out evaluation is deliberately unavailable for
this comparison path.
