# Writing handoff for Aditya

Please write **Discussion and Conclusion** as one section, followed by **Related Work**. The [draft](main.tex) still has separate placeholders. Combine them when you write. The [paper outline](outline.md) and [literature review](../docs/bottle-literature.md) give the broader context. This guide follows [PR #100 at df5aca0](https://github.com/sunildkumar/cv_final_project/blob/df5aca033274fc80d7415b922f51430d00051043/paper/main.tex).

The question tying both sections together is **does explicitly learning to predict a future visual representation help a model anticipate events better than predicting them directly from the observed video?** Our strongest evidence comes from comparing what the classifier can do with the current clip, a predicted future embedding, and an embedding of the actual future clip.

## 6. Discussion and Conclusion

Aim for four paragraphs. Use the results below as evidence to choose from. The reader has already seen the tables.

### 1. Answer the question

Start with the controlled motion task. Direct and joint prediction gave nearly identical mean position errors three seconds ahead (1.715 and 1.719 pixels). Both learned useful motion cues. Adding a future embedding objective gave no measurable advantage. The drawer experiment introduces the difficulty of defining when a failure begins. Check Section 3 once its results are written before making a claim about that comparison.

Then lead with the bottle result. Every half second, the model saw the latest 0.8 seconds of video and predicted failure, completion, or continuation over the next two seconds. [Table 4 in the draft](main.tex#L579-L602) reports three-seed means on 7,201 held-out windows from 150 scenes.

| Input alongside the current embedding | Test macro-F1 | Change from current only, percentage points (95% CI) |
| --- | ---: | ---: |
| None | 78.42% | — |
| MLP prediction | 78.71% | +0.29 [−0.35, +0.91] |
| Transformer prediction | 79.11% | +0.70 [−0.10, +1.48] |
| Actual future embedding | 92.09% | +13.68 [+12.14, +15.35] |

The actual future clip contained information that substantially improved classification. Neither predictor produced a statistically clear gain over the current clip alone. Both intervals allow small improvements. The oracle requires future footage and serves as a diagnostic comparison.

### 2. Explain why the distinction matters

A deterministic MLP that sees only the current embedding cannot supply new observations. Predicting the future can still help by giving the model extra training supervision or making useful patterns easier for a classifier to extract. The Transformer also received a spatial grid from the current clip, so its inputs contained more detail than the pooled embedding alone.

Use Section 5 to explain what the models learned. These are **validation diagnostics on 1,429 windows from 30 scenes**, separate from the test comparison above.

- The predictors cut mean squared error by about 63% relative to copying the current embedding. [Physical probes](../docs/experiments/bottle-physical.md) recovered future bottle position more accurately from the MLP prediction than from the current embedding (6.99 versus 11.31 cm). Predicting whether the bottle would tip remained difficult.
- [Figure 6](figures/bottle-error-by-outcome.png) compares correct and incorrect classifications. On mistakes, overall embedding error was 28% higher and error along the linear oracle’s decision directions was 143% higher. This association does not establish that those errors caused the mistakes. The [original error study](../docs/experiments/bottle-paper-embedding-error.md) used quartiles. Figure 6 regroups the same predictions by correctness.
- [Weighting dimensions using the linear oracle](../docs/experiments/bottle-weighted.md) performed much like randomly shuffling those weights. [Auxiliary KL loss](../docs/experiments/bottle-fit-audit.md) improved agreement with the MLP oracle’s probabilities without improving downstream macro-F1. The KL comparison also varied predictor depth.

### 3. Set limits on the claim

Training windows overlap, so 33,043 pairs represent far fewer independent situations. Generating diverse simulated trajectories was expensive. The main test covers new scenes within one simulated task. We cannot infer generalization to other tasks or physical robots.

A short camera clip may leave several plausible next actions. We deliberately withheld policy features and planned actions. We also timestamped bottle failures by simulator confirmation. A bottle may already be visibly falling before the rule confirms a tip. Predicting confirmation does not establish enough warning time to intervene.

### 4. End with the most informative next tests

The [interpolation experiment](../docs/experiments/bottle-oracle-diagnostics.md) showed that moving predictions partway toward the actual future embedding helped a frozen classifier. It used future information and cannot tell us whether scaling will produce those corrections. Prioritize two or three directions.

- Vary scene diversity and predictor capacity independently to test which limits performance.
- Compare a longer visual history with the same current-clip baseline to test whether earlier motion resolves ambiguity.
- Train a visual representation specifically for failure anticipation and predict that representation. Section 5.4 changed the loss while keeping the target fixed.
- Build on the [existing conditional VAE work](../docs/experiments/bottle-scale-cvae.md) by classifying multiple plausible futures separately and combining their outcome probabilities. Check the previous aggregation rule before describing what would be new.

Close by returning to the research question. The models learned useful aspects of future motion, but the experiments provide little evidence that predicting these embeddings consistently improves event anticipation.

## 7. Related Work

Give the most space to **V-JEPA 2, AVT, Foresight, and ReAP**. Organize the discussion around the comparisons below. Add citations to [references.bib](references.bib) as needed. V-JEPA 2 already has the key `assran2025vjepa2`.

### Predictive visual representations

- [V-JEPA 2](https://arxiv.org/abs/2506.09985) motivates learning in video representation space and supplies our frozen encoder. Distinguish the encoder from the residual predictors we trained on its outputs.
- [Anticipative Video Transformer (AVT)](https://openaccess.thecvf.com/content/ICCV2021/papers/Girdhar_Anticipative_Video_Transformer_ICCV_2021_paper.pdf) uses future-feature supervision for human action anticipation. Connect it to our joint model, where predicting an embedding is an auxiliary training objective. In the two-stage model the event classifier receives the predicted embedding directly.

### Predicting robotic failures

- [Foresight, Appendix 12.2](https://arxiv.org/html/2606.23085v1#S12.SS2) is the closest current-versus-predicted latent comparison. Gains vary across architectures and environments. Foresight uses proposed actions and episode outcomes. We use video alone at inference and predict the first confirmed event within a fixed horizon.
- [ReAP, Section 5.4 and Table 3](https://arxiv.org/html/2610.16309v1#S5.SS4) predicts a failure-supervised representation conditioned on proposed actions. Its retrained zero-action comparison shows that actions helped in that setting. This motivates discussing what a short video leaves uncertain. It cannot establish why our method struggled.
- [SAFE](https://arxiv.org/abs/2506.09937) draws on internal policy features. [Sentinel](https://proceedings.mlr.press/v270/agia25a.html) combines semantic monitoring with action consistency. Use these to explain what information different monitors can access at inference.

### What counts as anticipation?

Distinguish judging a completed attempt, detecting a visible failure, and anticipating an event within a future interval. The drawer task estimates visible onset. The bottle task predicts simulator confirmation. Neither directly measures whether an intervention would succeed.

- [FailureSpot](https://arxiv.org/abs/2609.04277) connects visible deviations with recovery and temporal localization. [PREFAIL](https://arxiv.org/abs/2607.16921) considers how late an intervention can still work.
- [FailBench](https://arxiv.org/abs/2609.03611) evaluates outcome judgments on completed recordings. [TempCompass](https://aclanthology.org/2024.findings-acl.517/) tests temporal reasoning against static shortcuts. These are most useful if the paper includes the VLM or single-frame comparisons.

Use prior work to explain choices of inputs, targets, and timing. Published binary detection scores and our three-class window macro-F1 measure different tasks.
