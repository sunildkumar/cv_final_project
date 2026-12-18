# 2026-12-18 — Paper review; Manuscript

## Work and tooling

Sunil requested a fresh draft for the next writing session. Codex used Git and GitHub CLI to merge #100 into the shared paper branch and start this branch at ef3190d. The opening commit adds only this log.

## Agent failures and corrections

The installed GitHub CLI did not support the requested headRefOid field. Codex checked the exact head through the pull request API before merging.

## Human diagnosis and implementation

Sunil directed the merge and the split between writing sessions. No new manuscript edits have been reviewed yet.

## Verification and evidence

The three CPU checks and GitGuardian passed on #100. Git showed no changes under paper/ between df5aca0 and the merge commit. The saved main.tex matched the reviewed source.

## Remaining limitations

Writing is in progress. This opening commit changes no experiment results or manuscript text.

## Section 5 revisions

Sunil chose to focus Section 5.4 on feature weighting, requested clearer classifier terminology and moved Related Work before Conclusion. Codex removed the KL comparison from the manuscript, retained the underlying [experiment report](../experiments/bottle-fit-audit.md), and cited Kang et al. for the related feature weighting idea.

Codex checked the [weighting experiment](../experiments/bottle-weighted.md) archives for seeds 2026–2028 using NumPy. Each vector had 1,024 entries, mean one, and an exact shuffled permutation. Across seeds, 19.08% of weights were below 0.5 and 5.99% exceeded 2. The Codex LaTeX compiler passed. Codex inspected the revised heading, equations, table and reference in Tectonic previews. Section 5 reports validation diagnostics.

## Drawer forecasting and robot baselines

Sunil reviewed the wording and requested rates in Table 2 and errors by object in Table 3. Codex revised Sections 3 and 4, added Qwen results and citations, and included the annotation and forecasting prompts in the appendix.

Codex initially described the two baseline checkpoints as interchangeable in the probe comparison. The [state probe report](../experiments/state-probes.md) identifies the original baseline as the one used for Table 3. Table 2 now uses that baseline throughout. The [held-out results](../experiments/raw-held-out-attention.md) document the other baseline and differences in training hardware. The shared seed does not guarantee identical training randomness across devices.

Codex checked the test rates against the per-run CSV files and the object errors against state-heldout.json. The LaTeX build passed and Codex inspected the revised tables in the rendered PDF. A pre-existing width warning remains in the synthetic results table.

## Combined manuscript review

Sunil requested integration of Aditya's Related Work and Discussion and Conclusion. Codex merged #103, preserving both the Qwen citation and all five incoming bibliography entries where both branches inserted references. The combined source passed git diff --check and compiled with cached Tectonic. The rendered conclusion extends onto page 11. The synthetic results table still overflows its column. Title, abstract, contributions, and agent log remain unfinished.
