# 2026-12-18 — Related work

PR: [#103 — Draft Related Work for the final paper](https://github.com/sunildkumar/cv_final_project/pull/103), targeting the writing branch in PR #102.

## Work and tooling

Aditya requested three accessible, connected Related Work paragraphs.
Codex read the outline, current introduction, literature notes, and writing
handoff, then edited `paper/main.tex` and `paper/references.bib` in place.
The paragraphs connect predictive representations, robotic monitoring, and
failure timing to the paper's questions. Six works are cited; five new
BibTeX entries supplement the existing V-JEPA 2 citation.

## Agent failures and corrections

The CVF AVT page was inaccessible through the web tool. Codex used the
paper's arXiv record to verify its authors, venue, and joint future-feature
objective. No manuscript compiler error was observed.

## Human diagnosis and implementation

Aditya chose the three-paragraph scope and requested consistency with the
paper's accessible style. Human review of the new prose remains pending.

## Verification and evidence

Web reads checked the primary arXiv records for AVT (2106.02036),
V-JEPA 2 (2506.09985), Foresight (2606.23085), ReAP (2610.16309),
FailureSpot (2609.04277v2), and PREFAIL (2607.16921), plus Foresight's
HTML paper. The existing literature notes supplied the comparison context.
The desktop `compile_latex_document` tool returned success for the saved
`paper/main.tex` with the new bibliography entries. No experiments were run.

## Remaining limitations

This is a concise selected-literature discussion, not an exhaustive survey.
It makes no numerical cross-paper performance comparisons. Compilation
checks document validity, not independent scientific review.

## Placement revision

Aditya placed Related Work before the combined Discussion and Conclusion
and requested minor contextual revisions. Codex preserved that section
order and changed the paragraph endings to refer back to the completed
experiments, scope the observed forecast gains, and lead into the practical
limits of warnings and intervention. No additional literature claims or
citations were introduced.

Aditya subsequently requested simpler wording for the FailureSpot, PREFAIL,
and event-timing discussion and accepted the revision. The revised source
compiled successfully in the desktop editor, and `git diff --check` passed.
Aditya authorized committing and pushing the draft on
`codex/aditya-paper-dec18`. Independent human checking of the cited papers
has not been recorded.

## Synchronization and conflict resolution

Aditya authorized fetching the latest target branch, preserving Sunil's
updates and our Related Work, compiling, and pushing the resolution to #103.
The target had advanced from `fe6ffcf` to `aacc600`. Merging it produced
conflicts in the manuscript and bibliography. Codex retained Sunil's revised
feature-importance discussion and removal of the auxiliary-KL material,
inserted our unchanged Related Work into his current section order, and
combined his new Kang et al. reference with our five bibliography additions.
His Conclusion heading was preserved; the duplicate word in "There there"
was corrected. The earlier failure to synchronize before PR creation caused
these overlaps to be left for review instead of resolved beforehand.

The desktop LaTeX compiler returned success for the combined manuscript.
Checks found no conflict markers, a single Related Work heading, no restored
auxiliary-KL table, and no whitespace errors. The comparison against the
latest target contains our Related Work and citations plus the duplicate-word
correction, preserving the rest of Sunil's manuscript. No experiments ran.

## Discussion and Conclusion draft

Aditya requested a roughly two-paragraph discussion and conclusion based on
Sunil's writing handoff, focusing on the research questions rather than
repeating numerical results. Codex reread the handoff and current bottle
results and drafted two paragraphs under a combined heading after Related
Work, preserving Aditya's requested section order. The draft distinguishes
actual-future information from predicted features, describes the diagnostic
evidence as associative, and notes scene generalization, overlapping windows,
unobserved actions, and event-timing limits. It proposes targeted future tests
without claiming their outcomes. The removed KL material was not restored.
Human review of these new paragraphs remains pending.

Aditya reviewed the draft, adjusted its paragraph breaks, and explicitly
requested committing it without adding numerical results. Codex preserved
that wording and removed one trailing space flagged by `git diff --check`.
The saved manuscript compiled successfully with the desktop LaTeX compiler.
