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

The December 1 snapshot covers 938 paired predictions. The completed audit
covers 2,349 paired predictions. Provider defaults govern internal frame
sampling, and excluded predictions limit how broadly to read the scored-only
means. The paid probe measured one request.

## December 16 completion audit

Sunil requested integration of the completed sweep. Codex worked in a separate
checkout pinned to the PR head and recovered the final counts and errors from
local artifacts. It verified test membership and uniqueness, hash agreement
across records and retained clip bytes, answer parsing, coordinate-based
errors, both summaries and overlap, and the existing interim snapshot against
all corresponding local terminal records. The previous in-progress status
described the snapshot date and is now qualified as historical. No requests
were sent, and no new human verification or code review has been recorded.

The first local test attempt hit the sandbox cache restriction; the accessible
offline cache then lacked a locked wheel. The suite was retried in an isolated
temporary environment with the normal uv cache.

[Completed sweep, aggregate evidence and artifact digests](../experiments/s5-openrouter-video-pilot.md#completed-held-out-sweep)

The retry passed 171 tests with 20 skipped using
`make test PYTEST_ARGS="-q --tb=short"` with CUDA hidden.
