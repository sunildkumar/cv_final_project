# 2026-12-01 — OpenRouter evaluation; Interim results snapshot

PR: [#37](https://github.com/sunildkumar/cv_final_project/pull/37)

## Work and tooling

Codex built the free OpenRouter runner for the S5 synthetic held-out split.
The runner regenerates observed MP4s with the pinned S5 configuration, submits
them with the fixed prompt, and checkpoints each completed result. A monitoring
subagent took over periodic worker checks. This PR includes the evaluation
report and a per-clip snapshot of the 1,980 responses saved at capture time.

## Agent failures and corrections

The first pilot allowed all 8,192 completion tokens to go to reasoning, which
sometimes left no final coordinate. A two-clip check verified a separate
4,096-token reasoning limit on both free NVIDIA routes before the sweep. An
unhandled connection close in the live quota check later stopped the worker.
Codex extended the transport retry handler and resumed from 662 saved responses.
The paid probe's provider exceeded the requested reasoning cap.

## Human diagnosis and implementation

Sunil supplied a spending-limited OpenRouter key, chose the free routes for the
ongoing sweep, and authorized one paid cost probe. No human implementation or
code review has been recorded.

## Verification and evidence

- The locked CPU suite passed with 171 passed and 20 skipped. New tests checked
  the video-only request, local scoring, and skipping saved results on resume.
- The tracked runner and current worker snapshot matched byte-for-byte. The
  CPU prepare-only check regenerated the exact MP4 and metadata for
  `test/000102` from the current checkout.
- Each snapshot error was recomputed from the saved prediction and target.
  Sample IDs were checked for split membership and duplicates per model.
- [Experiment report](../experiments/s5-openrouter-video-pilot.md)

## Remaining limitations

The sweep remains in progress. The free daily quota limits throughput.
The published snapshot covers 938 paired predictions, and provider defaults
govern internal frame sampling. The paid probe measured one request.
