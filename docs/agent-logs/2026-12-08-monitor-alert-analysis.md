# 2026-12-08 — Monitor alert analysis

## Work and tooling

The training agent implemented the zero-shift monitor. The data agent
assembled provisional Gemini annotations. Codex ran the GPU qualification
in leased tmux sessions and independently reconstructed the split, timing
masks, validation threshold, elapsed-time scores and alarm events. NumPy
and Matplotlib produce the audit and figures.

## Agent failures and corrections

The first remote check preceded the annotation transfer. The data agent
confirmed the mirrored input before launch. No disagreement appeared in
the independent smoke checks.

## Human diagnosis and implementation

The user chose zero-shift timing. No human verification of the annotation
timestamps or review of this code is recorded.

## Verification and evidence

CPU fixtures exercise timestamp rounding, terminal exclusion, unresolved
timeouts, tied threshold boundaries, premature alarms, late misses and
capped delay. The independent audit passed all nine smoke models. See the
[experiment report](../experiments/task3-monitor-alert-audit.md).

## Remaining limitations

Full-video annotations can reflect hindsight. The initial engineering
qualification uses only an internal partition of the training scenes.
