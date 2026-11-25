# 2026-11-25 — Sliding forecast playback

## Work and tooling

Codex agents implemented the forecast and rendering tools and reviewed the
causal input timing. The coordinator ran the pinned GPU inference, reproduced
the video locally from numeric forecasts, and checked representative frames.

## Agent failures and corrections

The first replay used forecast heads on CPU. The largest per-coordinate
difference from saved CUDA evaluation was 0.0071 px. Running the heads
on CUDA with the original evaluation batch geometry and deterministic
settings reproduced all four first-cutoff outputs exactly.

## Human diagnosis and implementation

Sunil requested a fast test example, visible prediction and truth markers,
and an inference at each available frame.

## Verification and evidence

The [experiment report](../experiments/s5-sliding-forecast.md) records the
sample-selection rule, 38 causal cutoffs, original checkpoint checks, and
reproduction commands. The local H.264 playback contains 161 frames at 9 fps.

## Remaining limitations

The replay covers one test trajectory with overlapping observation windows.
