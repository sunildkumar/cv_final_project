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
