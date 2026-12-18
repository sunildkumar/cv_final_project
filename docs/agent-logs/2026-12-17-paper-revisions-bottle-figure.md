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

## Continuous forecasting revisions

Sunil clarified the motivation for action noise, requested explicit event definitions and corrected the interpretation of the oracle comparison. Codex revised Sections 3 and 4 and corrected an initial claim that both classifiers used 128 hidden units. The current-only model used 256 and the oracle used 128.

The desktop compiler passed. The [fit audit](../experiments/bottle-fit-audit.md) provides the validation scores. The [cosine replay](https://github.com/sunildkumar/cv_final_project/blob/fb3162b/docs/experiments/bottle-paper-embedding-cosine.md) reproduced all three MSE values on the same 1,429 validation pairs and measured standardized cosine distance. The draft flags validation results for follow-up. The final layout remains visually unverified.

## Held-out forecasting and error analysis

Sunil directed the interpretation and flagged the confusing quartile comparison. Codex revised Sections 4 and 5, added the interpolation and error figures, and separated the two oracle-guidance comparisons. The draft distinguishes held-out event classification from validation diagnostics.

For Figure 6, Codex reproduced all eight quartile accuracies from the [archived per-window predictions](../experiments/bottle-paper-embedding-error.md). For each seed, group the 1,429 matched windows by whether the largest forecast logit selected the correct class. Average each group’s mean error over three seeds, then divide the incorrect mean by the correct mean. The ratios were 1.28 for overall MSE and 2.43 for projected MSE. These are descriptive associations. No models were retrained for the figure.

Codex checked the [weighting controls](../experiments/bottle-weighted.md) and [KL comparison](../experiments/bottle-fit-audit.md), compiled the saved source in Codex, and visually inspected the revised equations and tables on pages 8 and 9 in a local Tectonic preview.
