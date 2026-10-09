# 2026-10-08 — Synthetic motion; Forecasting

PR: not created; local, uncommitted work requested by Aditya. No push performed.

## Work and tooling

Codex read the repository instructions, the agent-log template, Sunil's quoted
request, and the uploaded working proposal PDF. Used shell/file tools, bundled
pypdf for text extraction, Poppler plus image viewing for proposal inspection,
uv for dependencies/execution, NumPy for CPU synthesis/regression, Pillow for
contact sheets, and pytest. No subagents were used. The PDF was context, not an
instruction to complete its TODOs.

Implemented deterministic lazy video generation, exact future center labels,
constant velocity/acceleration, configurable appearance/timing/motion/splits,
NPZ export, resolved-config/environment manifests, contact sheets, centroid
sanity baselines, two example configs, focused tests, and usage/results docs.
Added NumPy/Pillow using `uv add`, which regenerated `uv.lock`.

## Agent failures and corrections

Initial `uv add` failed because the sandbox prevented writes to uv's global
cache. Redirecting the cache exposed a second restricted Python-install path;
redirecting that path reached a network/DNS restriction. A reviewed escalation
for `uv add` succeeded and installed Python 3.12.14 and runtime dependencies.
The first `make test` attempt could not download missing pytest dependencies
inside the network sandbox. A reviewed `uv sync --locked --dev` escalation
installed them; rerunning tests with a writable temporary cache succeeded.
These were environment/tooling failures, not passing checks.

No implementation test failure was observed in the first completed test run.
This does not imply that the generator or model experiments are bug-free.

## Human diagnosis and implementation

Sunil proposed the synthetic constant-velocity/acceleration forecasting task,
configurable speed/shape ranges, speed holdouts, and numeric future-position
labels. Aditya requested implementation with proposal/repository context and
local progress without pushing. No human code implementation, diagnosis of
this change, or review of generated samples/results is recorded yet.

## Verification and evidence

- `UV_CACHE_DIR=/private/tmp/cv-uv-cache make test PYTEST_ARGS=-q`: 38 passed
  in 3.04 seconds on Python 3.12.14, macOS arm64 CPU. Checks cover exact label
  equations/timing/units, independent deterministic splits, supplied speed gaps,
  continuous visibility including reversals, subpixel rendering, configuration
  failures, numeric NPZ round trips, CLI overwrite refusal, baseline forecasting,
  and insensitivity of baselines to poisoned privileged observed positions.
- Both documented `generate_motion` commands ran with `--baselines` and the
  writable uv cache prefix. Each exported 640 samples to ignored `outputs/`.
  Runtime versions: NumPy 2.5.3, Pillow 12.3.0. Dataset manifests record full
  configs, Python/platform/device, Git revision, and dirty working-tree state.
- Baselines fit only training data and obtain observed centers from raster
  inputs. At +5 seconds on `test_fast`, trained-linear mean Euclidean error was
  0.0616 pixels for velocity and 0.2643 pixels for acceleration; persistence was
  15.0715 and 15.4664 pixels. Full per-horizon metrics remain in ignored outputs;
  summary and commands are in `docs/synthetic-motion.md`.
- Generated contact sheets were inspected by the agent using image viewing;
  future preview panels are marked TARGET and are absent from NPZ inputs.
- An independent read-back audit of all 1,280 exported NPZ samples passed:
  split file counts, input/target shapes, initial speed bounds, exact analytic
  targets, and visibility at 501 times per trajectory. `git diff --check` passed;
  `git status --short --ignored` confirmed generated outputs are ignored.
- No CI run, human review, GPU run, V-JEPA extraction, or GRU/transformer training
  is claimed. No commits, pushes, or PR creation performed.

## Remaining limitations

Single object, clean background, fixed deterministic dynamics, no noise,
occlusion, bounces, event labels, or real-data evaluation. In acceleration mode,
holdouts constrain initial speed only. Keeping trajectories visible couples
starting location to travel. These can permit shortcuts. Default ranges are
strictly separated, but custom ranges are the experimenter's responsibility.
Baseline results are one-seed pipeline evidence, not proof of model quality or
real-video generalization. Architecture fitting and human review remain next
steps. Generated artifacts are local and intentionally excluded from Git.
