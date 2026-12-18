# 2026-12-17 — Paper revisions; bottle figure

PR: [#100](https://github.com/sunildkumar/cv_final_project/pull/100)

## Work and tooling

Sunil revised the manuscript with Codex. Codex updated the synthetic methods, baselines, results, references, VLM prompt appendix, policy description and bottle task motivation. A review agent extracted six Agentview frames with FFmpeg.

## Agent failures and corrections

The initial prompt formatting compiled but appeared proportional in the editor. Sunil flagged this in a screenshot. Codex selected a typewriter font directly and checked character widths.

## Human diagnosis and implementation

Sunil edited the task description and requested explicit loss definitions, a shorter results comparison, and a figure showing why placement stability matters.

## Verification and evidence

The desktop LaTeX compiler returned success. The prompt matched the saved OpenRouter protocol after whitespace normalization. The [bottle collection protocol](../experiments/goal2-bottle-collection.md) defines release and stability. The agent verified the shared reset and simulator records for scene 0000, attempts 3 and 4. Source frames at 20 Hz were 73/93/133 and 76/96/136. Both attempts met native success, but the second bottle tipped. Codex inspected all six images.

## Remaining limitations

The final rendered page layout and font appearance remain visually unverified. No experiments were rerun.

The follow-up names and cites the LIBERO-Goal task, explains the self-supervised predictor and oracle comparison, and enables CVPR page numbers. Desktop compilation passed. The rendered page numbers remain visually unverified.
