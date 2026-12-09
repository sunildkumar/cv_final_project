# 2026-12-09 — Validation warning curves

The orchestration agent requested validation-only operating points and
lead distributions. The modeling agent reused the training agent's
Gaussian scorer and wrote the threshold sweep, plots and boundary tests.
No human verification reported. The first demonstration had used an
observed-window threshold. Full active calibration in this analysis also
informed the correction in PR #63. The selected example retained its lead.

Two CPU tests passed in both environments. Codex inspected the rendered
curves and 10% histogram and checked the 5% auxiliary result against the
existing export. See [report](../experiments/validation-warning-curves.md).
