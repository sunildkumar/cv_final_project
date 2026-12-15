# 2026-12-09 — Bottle forecast; Diagnostics

PR: https://github.com/sunildkumar/cv_final_project/pull/77

## Work and tooling

The Codex diagnostics agent implemented and ran the frozen-head
substitutions, wrote the report and rendered the figures. An independent
Codex agent reconstructed the metrics and paired intervals from the
original score bundles and checkpoints. The coordinating Codex agent
reviewed the figures and requested clearer axis labels and margin on
the primary score scatter. Tools included Git, GitHub CLI, uv, NumPy,
pytest, SSH, Matplotlib and Poppler. All scoring used CPU and previously
saved embeddings. No training, encoding, paid model call or W&B run was
performed.

## Agent failures and corrections

The first synthetic fixture incorrectly expected 2.25 for the variance
ratio. Hand calculation gave actual variance 8 and replacement variance 9,
so the expected ratio was corrected to 1.125. The scoring implementation
was unchanged. The independent reference initially used an absolute AP
comparison tolerance of `4e-16`. A `5.55e-16` difference from summation
order in the independent AP implementation exceeded it. The repeat
passed at `1e-15`. The production replay uses the original scorer and
requires array-exact equality for the actual-future controls.

## Human diagnosis and implementation

No human implementation or manual result review is recorded.

## Verification and evidence

- `make test PYTEST_ARGS="-q tests/test_bottle_diagnostics.py"` passed
  five synthetic CPU tests. `make test PYTEST_ARGS="-q"` passed 180 tests
  with 21 skips.
- On bumbershoot2, revision `f8e45b4` replayed all saved actual-future
  logits, thresholds and bootstrap curves exactly for both frozen oracle
  heads at all five leads. A second replay produced byte-identical JSON
  and NPZ files.
- The independent CPU reference audited all 40 result rows and 2,000
  draws. Its source SHA-256 is
  `5318d7f704a1f5f2d1e23ce8604d23553c16acd163aa8ec6272c4ef153ebcee4`.
  The reference and receipt are in `independent-audit/` under the result
  directory in the [experiment report](../experiments/bottle-forecast-diagnostics.md).
- The four PNGs and rasterized PDF pages were visually inspected. The
  run directory contains the figures and per-attempt scores.

## Remaining limitations

This uses already inspected test attempts and a fixed single-seed fit.
The scene intervals cover paired sampling variation on the observed
scenes. No independent holdout or repeated fitting was performed.
