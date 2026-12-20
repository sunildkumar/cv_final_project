# 2026-12-16 — Final paper

PR: [Final paper draft](https://github.com/sunildkumar/cv_final_project/pull/98)

## Work and tooling

Sunil chose the question-led structure and asked for a shared draft PR for him
and Aditya. The agent recorded the outline, moved Related Work after the
conclusion at Sunil's direction, and copied the saved manuscript and build
support into a separate Git worktree based on current GitHub `main`.

## Agent failures and corrections

No manuscript defect introduced by the agent was observed in the draft build.
The first GitHub CLI authentication check failed in the restricted shell.
The GitHub comparison and branch checks succeeded with network access.

## Human diagnosis and implementation

Sunil supplied the saved manuscript edits and approved the outline and section
order. Aditya's review and contributions to this draft have yet to be recorded.

## Verification and evidence

- Verified GitHub `main` at `229f904aac34799cfdfc8b6424f5a5e6967a4cf1` before
  creating the worktree.
- Compared all 17 copied paper files byte for byte with the saved working copy.
- Ran `tectonic main.tex` from `paper/` in the new worktree. Tectonic built an
  ignored `main.pdf` successfully, including after the saved introduction was
  refreshed from the original checkout.
- Checked the staged paths for scope. `git diff --cached --check` flagged
  existing whitespace in the saved manuscript, section stubs, and the vendored
  bibliography style. Kept those files byte-identical to their saved sources.

## Remaining limitations

The manuscript is a work in progress. The build checks LaTeX compilation.
The manuscript's claims, figures, and final Agent Log appendix still require
review. This PR introduces no new experiments.

## Single-file manuscript

Sunil wrote the opening paragraph and chose the three approaches to introduce. Codex added their mathematical definitions and moved the eight section headings into main.tex at his request. Both saved copies matched and compiled successfully in the desktop LaTeX editor after consolidation.

## Introduction and forecasting diagram

Sunil revised the motivation, selected the three-panel diagram and requested a generic machine part. Codex generated the illustration with OpenAI image generation and edited the introduction, notation and caption. Sunil caught that the inline labels appeared unbolded despite successful compilation. Codex switched to the CVPR bold face, verified that LaTeX selected a distinct font and compiled the shared manuscript with the figure. The saved source and PNG matched the editor checkout byte for byte.

## Drawer experiment and references

Sunil drafted and revised the robotics motivation and chose the failure-labeling focus. Codex extracted six frames from scene 180, attempts 0 and 4, added the comparison and citations, and documented the onset definition. The manuscript and figure files matched the saved editor checkout before upload.

## Synthetic section draft — December 17

Aditya supplied screenshots of Sunil's agent's synthesis and requested a
Section 2 draft based on `docs/experiments/synthetic-single-clip.md`.
Codex read the outline, introduction, and existing robotics section and
edited `paper/main.tex` in place. The report is absent from this paper
branch; Codex read it directly from the fetched
`origin/codex/synthetic-single-clip` branch, alongside the matching model
definition and existing S5 data documentation. No branches were merged.

The draft uses the matched direct/joint single-clip comparison and includes
the four-row baseline table, horizon, units, split sizes, auxiliary-target
overlap, paired interval, and single-seed/reused-test limitations. It treats
the screenshot's label-efficiency experiment as a proposal, not a completed
result. Historical VLM scores with different input and coverage conditions
were omitted from the matched table. No agent-introduced manuscript error
was observed during this edit. The initial attempt to read the experiment
report from the local branch failed; reading the fetched experiment branch
resolved the missing source.

The desktop editor's `compile_latex_document` returned success for the saved
`paper/main.tex`. `git diff --check` passed before this log update. Reported
numbers were checked against the experiment report; raw predictions and
model training were not rerun. After an accidental undo, Aditya asked Codex
to restore the section; the restored source compiled successfully. Aditya
then requested committing and pushing this draft to the existing paper PR
for Sunil to review. No independent scientific verification by a human is
recorded for this section.

## Bottle question and methods draft — December 17

Aditya requested only the question/hypothesis and methods for Section 4,
following the outline and the narrative style of the existing experiments.
Codex reread the manuscript and outline and checked the bottle collection,
continuous cache, streaming pilot, forecast, and matched Transformer reports.
The draft connects the drawer timing problem to simulator-confirmed bottle
events, explains the two-stage hypothesis, and documents event definitions,
causal windows, matched cohorts, model inputs, training, and evaluation.
Results and interpretation are left for subsequent work. Existing sections
were preserved. No experiment or held-out access was performed.

The first wording referred to earlier release-aligned analyses not described
in the manuscript. Codex removed that reference during review so the
transition depends only on the visible paper narrative. The initial draft
compiled successfully in the desktop editor; the revised saved version was
also compiled successfully. Aditya reviewed the prose, requested clearer
explanations of simulator labels, event timing, incomplete recordings, and
the three model conditions, and edited the section directly. Codex applied
the requested wording changes and preserved Aditya's removal of the training
and evaluation paragraph so Sunil can align it with his chosen results.
Aditya then requested committing and pushing Section 4 to the paper PR.
Two trailing spaces were removed after `git diff --check` flagged them.
No experiments or independent human verification of the scientific claims
were performed as part of these prose revisions.

## Appendix wording check

Sunil requested a grammar fix in B.1 and kept the missed-grasp account
unchanged. Codex corrected the sentence about how new agents used experiment
reports, rebuilt the merged manuscript with Tectonic, and checked the text
on page 11. References still start on page 10. No experiments were rerun.
