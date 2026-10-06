# 2026-10-06 — uv; pytest CI; Agent workflow

PR: https://github.com/sunildkumar/cv_final_project/pull/1

## Work and tooling

Codex created the uv/Python environment
configuration, pytest scaffold, GitHub Actions workflow, and documentation.
The team specified uv, pytest, CPU CI, and the Agent Track. At the team's request,
Codex also changed logging to one dated document per PR and added a PR template
requiring a link to the new log.
Codex added Makefile targets for help, setup, locked dependency sync, CPU tests,
and lockfile generation. The README, agent instructions, and GitHub Actions use
the same Makefile commands. `PYTEST_ARGS` supports selecting tests and verbosity.

## Agent failures and corrections

The initial web-tool fetch could not access the course page.
Search results returned prior-year requirements that omit this year's tracks.
Those results were not used as the 2026 requirements; a direct fetch of the
supplied 2026 page succeeded and supplied the track-specific instructions.
An initial file patch incorrectly combined delete/add operations for README.md
and was rejected before any files changed; replacing it with an update worked.

## Human diagnosis and implementation

No human code review or manual diagnosis recorded yet.

## Verification and evidence

On macOS with Python 3.12.8, uv 0.11.17, and pytest 9.1.1,
`uv sync --locked --dev --offline` succeeded after the initial dependency
download. `CUDA_VISIBLE_DEVICES='' uv run --locked --offline pytest` passed
(1 test). The test imports the installed package from a temporary directory
with Python's isolated mode, so it cannot rely on the repository working
directory. TOML and workflow YAML parsed successfully; PR/main triggers, CPU
runner settings, and locked test commands were checked. `git diff --check`
passed. The initial [GitHub CPU test run](https://github.com/sunildkumar/cv_final_project/actions/runs/37521174645)
also passed. These are agent-run checks, not human review or model evaluation.
The per-PR log migration was checked for filename/title format, expected files,
and removal of references to the old shared log. `git diff --check` passed again.
For the Makefile change, `make help` succeeded and `make -n setup lock` confirmed
the setup and lock recipes without running them. With the existing uv cache and
`UV_OFFLINE=1`, `make sync` succeeded and `make test PYTEST_ARGS='-q'` passed
(1 test). `git diff --check` passed after these changes.

## Remaining limitations

The project topic is not documented; the initial test only checks package
installation/import. GitHub rejected the requested main-branch protection update
because this private repository requires GitHub Pro for that feature. The per-PR
log requirement is documented in AGENTS.md and the PR template; it is not enforced
by an automated check or branch protection.
