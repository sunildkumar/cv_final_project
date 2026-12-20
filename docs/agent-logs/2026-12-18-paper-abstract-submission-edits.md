# 2026-12-18 — Paper abstract; Submission edits

PR: [#104](https://github.com/sunildkumar/cv_final_project/pull/104)

## Work and tooling

Sunil and Codex drafted the abstract for the paper in #98. Codex checked the first pages of all 15 sample reports and added the public repository link.

## Agent failures and corrections

The local pdfinfo build lacked the URL inspection option. Codex used Swift PDFKit with a writable module cache to verify the hyperlink in the compiled PDF.

## Human diagnosis and implementation

Sunil asked to explain how the two-stage method isolates the value of future information, emphasize the retrospective analysis and link the code. He approved the abstract text.

## Verification and evidence

The desktop compiler and Tectonic built the PDF. Codex inspected the first page, checked the reported macro-F1 values against Table 6 and verified the GitHub destination in the PDF annotation. No experiments were rerun.

## Remaining limitations

The manuscript still needs shortening. The synthetic table width warning predates the abstract.

## Agent Log appendix

Sunil revised the account of how the team delegated experiments, caught a mismatch between the intended and implemented synthetic inputs, and reviewed annotated rollouts. Codex drafted the appendix and linked the original tickets, reports, and cache regression test.

Sunil pointed out that one CI job's pass count did not answer how many tests the team wrote. Codex counted 496 distinct Python test functions across 114 test files at 6edc782. Parameterized runs can execute a function multiple times. The source count does not independently establish authorship.

Codex checked the counts of 97 dated logs and 84 timeline entries, compiled the manuscript, inspected the rendered appendix and checked PDF hyperlink destinations. No experiments were rerun.

## Individual contributions

Sunil described the division of experimental work and shared manuscript writing, then approved the paragraph for Appendix A. Codex added the paragraph and linked Sections 2 through 5. The desktop compiler and Tectonic succeeded. Codex visually checked the paragraph and section numbers on page 13. No new experiments were needed.

## Manuscript before shortening

Sunil selected the title, requested a narrower synthetic results table, and approved the drawer and bottle synthesis and the forecast horizon comparison. Codex checked the [five-horizon sweep](../experiments/bottle-horizons.md) against the validation results. The manuscript describes it as a separate experiment and records the split in a source comment. Only the two-second comparison in Table 6 used held-out test scenes.

The initial title wrapped its last word onto a separate line. Codex adjusted the break and inspected the title, Table 1, Section 4 and conclusion in rendered PDFs. The table width warning cleared. No new experiments were run.

## Paper layout

Sunil chose 10pt Times and a centered 7.1-inch text area after reviewing layout trials. Codex enabled T1 encoding because the original PDF used Latin Modern despite the template requesting Times. Codex verified the embedded Nimbus Roman font and visually inspected pages 1, 4 and 10 after widening the columns. The conclusion moved from page 11 to page 10. Line spacing and text height stayed unchanged.

## Abstract revision

Sunil requested a clearer distinction between observable physical state and robot failure. Codex revised the abstract using the external review and the results on physical state and classification errors. Tectonic rebuilt the paper and Codex visually checked the abstract, GitHub link and Figure 1 on page one.

## Introduction opening

Sunil approved combining the opening paragraphs. Codex led with the opportunity for intervention and the comparison with direct failure prediction, rebuilt the PDF and visually checked page one.

## Revisions through Section 3

Sunil selected the cuts, reviewed the wording and chose the clip labeling diagram. Codex streamlined Sections 1–3 and added the image generation credit. Sunil spotted that the replacement legend symbols in Figure 2 differed from the plot. Codex reused the original markers and matched the gold star in both places. Codex checked the rendered figures and tables, compared the drawer results with the experiment records and rebuilt the manuscript with Tectonic in the PR worktree. Sections 4–7 remained unchanged.

## Bottle experiment through Section 4.3

Sunil reviewed the task definition and asked to retain the architecture comparison and parameter counts. Codex revised the text, consolidated the oracle results into the downstream table, and checked both parameter counts against the model code. Tectonic rebuilt the PDF with BibTeX warnings. Codex inspected pages 4–6 and verified the subsection headings, figure and tables fit their columns.

## Event classification in Section 4.4

Sunil approved leading with the supervised comparison and naming the three-class task in the heading. Codex revised the method, zero-shot baselines, results and transition to Section 5. The first render split the word Classification across lines. Codex kept Event Classification together and checked the revised heading and transition on page 6 of the rebuilt PDF.

## Physical state probes in Section 5.1

Sunil pointed out that the proposed opening assumed a result the paper had yet to establish and asked how the probe training targets differed from evaluation targets. Codex revised the motivation, explained the persistence baseline and clarified the tipping comparison. Codex rebuilt the paper with Tectonic and checked both panels of Table 6, its caption and the results on page 7.

## Embedding error analysis and weighting in Sections 5.2–5.4

Sunil clarified that interpolation simulates better predictions and flagged ambiguity about which classifier determined correctness. Codex revised the experiment descriptions, figures’ captions, and interpretation of the shuffled control. Codex checked the scores against the oracle diagnostics and weighting reports, rebuilt the paper with Tectonic, and visually reviewed pages 7–9. The build completed with BibTeX warnings.

## Related work and conclusion

Sunil flagged unsupported claims that AVT and Foresight motivated design choices. Codex checked the original handoff and corrected the comparisons, including its own proposed attribution to AVT. Sunil reviewed the discussion of compute and generalization. Codex revised Sections 6 and 7, removed the requested appendix link, inspected the rendered edits and confirmed the final conclusion ends on page 9. Tectonic reported BibTeX warnings.

## Failure-definition formatting

Aditya requested each of the four bottle failure definitions on a separate
paragraph, matching the existing `\approachlabel` style. Codex preserved
the numbering and wording and changed the paragraph breaks and bold labels.
The desktop LaTeX compiler returned success, and `git diff --check` passed.
Aditya approved committing and pushing the formatting change. No experiments
or changes to event definitions were introduced.
