# LaTeX report

Write all sections and the appendix directly in `main.tex`. Add bibliography entries to `references.bib`.

Build from this directory with `tectonic main.tex` or, with TeX Live and
`latexmk` installed, `latexmk -pdf main.tex`. The build writes `main.pdf`.

`cvpr.sty` and `ieeenat_fullname.bst` come unchanged from the official
CVPR 2026 author kit, tag `CVPR2026-v1(latex)` at commit
`12909ae437f6dbc7435069cfdb4ca44c18e6a02f`. The document uses the
camera-ready settings enabled by `\usepackage{cvpr}`.
[Official release](https://github.com/cvpr-org/author-kit/releases/tag/CVPR2026-v1%28latex%29)
[Pinned source](https://github.com/cvpr-org/author-kit/tree/12909ae437f6dbc7435069cfdb4ca44c18e6a02f)
