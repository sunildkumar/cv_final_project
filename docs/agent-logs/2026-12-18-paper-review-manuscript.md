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
