# Agent Log working notes

Use these notes to prepare the required Agent Track appendix to the final report.
Record concrete agent failures and human verification as they occur. Do not
infer human review from an automated check passing.

## Entry template

- Date and task:
- Tooling and division of work (human / agent):
- Agent failures, incorrect approaches, bugs, or false claims:
- Human diagnosis or implementation:
- Verification commands, outcomes, and evidence:
- Remaining limitations:

## October 6, 2026 — Repository infrastructure

- Tooling and division of work: Codex created the uv/Python environment
  configuration, pytest scaffold, GitHub Actions workflow, and documentation.
  The team specified uv, pytest, CPU CI, and the Agent Track.
- Agent failures: the initial web-tool fetch could not access the course page.
  Search results returned prior-year requirements that omit this year's tracks.
  Those results were not used as the 2026 requirements; a direct fetch of the
  supplied 2026 page succeeded and supplied the track-specific instructions.
  An initial file patch incorrectly combined delete/add operations for README.md
  and was rejected before any files changed; replacing it with an update worked.
- Human diagnosis or implementation: no human code review or manual diagnosis
  recorded yet.
- Verification: on macOS with Python 3.12.8, uv 0.11.17, and pytest 9.1.1,
  `uv sync --locked --dev --offline` succeeded after the initial dependency
  download. `CUDA_VISIBLE_DEVICES='' uv run --locked --offline pytest` passed
  (1 test). The test imports the installed package from a temporary directory
  with Python's isolated mode, so it cannot rely on the repository working
  directory. TOML and workflow YAML parsed successfully; PR/main triggers, CPU
  runner settings, and locked test commands were checked. `git diff --check`
  passed. These are agent-run checks, not human review or model evaluation.
- Remaining limitations: the project topic is not documented; the initial test only
  checks package installation/import. GitHub-hosted CI has not yet run.
