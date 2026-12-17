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
