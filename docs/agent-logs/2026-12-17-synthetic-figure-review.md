# 2026-12-17 — Synthetic figure; separate review

PR: [#99](https://github.com/sunildkumar/cv_final_project/pull/99)

## Work and tooling

Codex added the linked figure to Section 2. The synthetic agent rendered archived forecasts for test/000846 and checked both Nemotron responses against the video hash and frame-99 target.

## Agent failures and corrections

The initial crop hid the scale of the object. The revision shows the full frame and uses true marker coordinates. Three commits originally went to the paper branch. At Sunil's request Codex reverted them and isolated the changes here.

## Human diagnosis and implementation

Sunil flagged the scale, selected the largest three-second displacement and requested the VLM markers and removal of the plot title.

## Verification and evidence

Codex inspected the plot and compiled the source with the desktop LaTeX compiler. Git verified the paper files match the compiled version from 49c3594. No new inference or training was necessary.

## Remaining limitations

The 9.81-pixel displacement is the maximum among 2,500 test trajectories. This example illustrates model predictions and cannot establish average performance.
