# Agent instructions

## Project context

This is Sunil Kumar and Aditya Jain's NYU Computer Vision final project for Fall
2026. The team has chosen the **Agent Track**. The topic and project format
(application/demo or research) are not yet documented; do not invent either.

Authoritative requirements: https://www.sainingxie.com/cv-fall2026/project/
(reviewed October 6, 2026). Recheck that page and course announcements before
relying on deadlines or submission details; no dates are listed on the project
page at the time of review.

### Course requirements

- Agent Track permits all AI tooling and expects ambitious scope. Grading
  emphasizes workflow design, verification, and failure analysis.
- Declare track and format in the proposal; restate the track in the final report.
  Track selection is final after proposal submission.
- Maintain incremental Git history. Any teammate may be asked to explain any
  part of the submission during the final code walkthrough.
- Maintain a per-PR file in `docs/agent-logs/` as work proceeds. The required final Agent Log
  appendix is excluded from the report page limit. Record tools and division of
  labor, agent-introduced bugs and false claims, human diagnosis or implementation,
  and verification evidence. Failures and human verification carry the most weight.
- Proposal: PDF via Gradescope, covering idea, significance, methodology, metrics,
  deliverables, risks, timeline, and compute needs.
- Final: write-up, code repository, presentation/poster, and individual contributions.
  Application/demo needs a functioning demo and explanation/evaluation; research
  needs a reproducible repository and a 4–9 page paper excluding references.
  Submissions use LaTeX and PDF unless the instructor approves an exception.

## Environment and commands

- Use uv for Python dependencies and execution. Python 3.12 is the development
  and CI version (`.python-version`); CI pins uv 0.11.17.
- Setup: `make setup` (runs `uv python install` and `uv sync --locked --dev`).
- Verify changes: `make test` (runs `uv run --locked pytest` with CUDA hidden).
  Pass pytest options with `make test PYTEST_ARGS="-q"`.
- Run `make help` to list targets. `make sync` installs locked development
  dependencies, and `make lock` regenerates `uv.lock` after dependency changes.
- Add runtime dependencies with `uv add <package>` and development dependencies
  with `uv add --dev <package>`. Keep `pyproject.toml` and `uv.lock` together.
- Never hand-edit `uv.lock`. Regenerate it with uv when dependency declarations
  change. Locked commands should fail if declarations and lockfile disagree.

## Weights & Biases

- Use the W&B team `cv-final-project` for all work in this project. Set
  `WANDB_ENTITY=cv-final-project` or pass `entity="cv-final-project"` when
  initializing W&B runs.
- Give every W&B run an explicit, readable name at initialization using
  `name=...` or `WANDB_NAME`. Use
  `<stage>-<model>-<dataset-or-task>-<variant>-seed<seed>-<unique-suffix>`,
  omitting only fields that do not apply. Put the distinguishing experiment
  setting in `<variant>` (for example, `baseline`, `lr1e-4`, or `no-augmentation`)
  and use a timestamp or short run ID as the suffix for independent attempts.
  Illustrative name: `train-resnet18-synthetic-baseline-seed42-20261124T173000Z`.
  Choose labels that reflect the actual run; keep them concise and consistent
  across related experiments so the dashboard is easy to scan. Preserve the name
  when resuming the same run.
- Record the full configuration, seed, and Git commit in run metadata; the
  readable name is a summary, not a replacement for reproducibility details.
- Store the W&B API key locally as `WANDB_API_KEY` in the root `.env` file.
  This file is ignored by Git; never commit API keys. Load it into the environment
  before running commands that need W&B authentication.

## Code and tests

- Put reusable code in `src/cv_final_project/` and tests in `tests/`. The repository
  currently contains only infrastructure and a package import smoke test.
- Write focused pytest tests for behavior and failure cases. Use small synthetic
  images/tensors, deterministic seeds, and `tmp_path` for output files.
- All current tests must work on CPU, explicitly select CPU devices, and require
  no network, downloaded models, large datasets, secrets, CUDA, or MPS.
- `.github/workflows/tests.yml` runs tests on PRs and pushes/merges to `main`.
  Keep the documented local command aligned with CI.
- Add CV/ML dependencies when the project needs them. If adding PyTorch or another
  accelerator-aware framework, keep CPU CI installation and execution working.

## Reproducibility and agent records

- For each completed experiment, check in a standalone Markdown report under
  `docs/experiments/` and link it from the PR description. If a PR covers several
  distinct experiments, link each report. Include the question, method and
  controls, exact reproduction commands and inputs, run settings and stopping
  rules, measured results with units, and limitations or failures. Link raw
  artifacts and W&B runs where available. The experiment report is the source
  of record for the method and results.
- When experiments or qualification runs support a PR, include the observed
  headline results directly in the PR description alongside the report link. Use
  a table when comparing models, configurations, or baselines. For each result
  state the dataset and split,
  sample count, metric and units, and scope of the evidence. Give the exact run
  or source revision, relevant settings and seeds, and links to the W&B runs,
  reports, or logs. If an artifact is local or on a server, identify its location.
  Include failed runs and unresolved limits that affect interpretation. State
  which experiments were not run when that matters to the PR's claims.
- Starting with S5, declare the data and cache versions, split membership,
  baselines, primary metric, seeds, run budget, and checkpoint selection rule
  before fitting. Log training and validation loss and pixel error over time to
  W&B, including the auxiliary loss when applicable. Select checkpoints using
  validation and reserve test for evaluating the fixed selections. Include test
  scores against baselines and W&B curve links in the PR. Label single-seed
  results and report variation when runs are replicated.
- Record data provenance, preprocessing, train/validation/test splits, model and
  dependency versions, seeds, commands, hardware, metrics, and baselines as needed
  to reproduce experiments. Do not treat unit tests as proof of model quality.
- Keep datasets, weights, generated outputs, and secrets out of Git. Use ignored
  local directories and document how to obtain required artifacts.
- Every PR must add one new Markdown Agent Log file in `docs/agent-logs/`, including
  documentation-only and human-only PRs. Use `YYYY-MM-DD-topic-one-topic-two.md`
  and title it `# YYYY-MM-DD — Topic one; Topic two`. Use the date the log is
  created in America/New_York and concise, lowercase, hyphenated filename topics.
  Choose a distinct topic slug if a filename already exists.
- Follow the template in `docs/agent-logs/README.md` and link the new file in the
  PR description. Update that PR's file as its work and verification progress;
  start a new file for the next PR instead of appending to an earlier PR's log.
  Use the Agent Log for division of work, failures, corrections, and verification
  history. Link the experiment report for the detailed method and results.
- Record concrete failures, corrections, and verification outcomes. Separate
  actual evidence from proposed checks; never invent successful runs, metrics,
  human reviews, or contributions. For human-only work, explicitly record that
  no agent was used. The per-PR records will supply the final report appendix.
- Keep changes understandable to both teammates and preserve incremental history.
